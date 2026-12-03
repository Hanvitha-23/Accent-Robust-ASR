#!/usr/bin/env python3
"""Leakage-free selection and held-out evaluation of multi-layer steering.

The mid-evaluation proposed layer sets {16,18}, {16,17,18}, and
{16,17,18,19}.  This implementation selects one predeclared configuration on
each fold's strict validation partition, after removing validation sentences
from vector estimation, then evaluates that frozen configuration once on the
target speaker.  It intentionally does not use test transcripts or phones.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

import compute_l2arctic_mean_shifts as ms
import evaluate_l2arctic_global_steering as ge
from evaluate_l2arctic_adaptive_alpha import (
    ACCENTS, FOLDS, DEFAULT_STRICT, atomic_json, atomic_npy, baseline_test_rows,
    candidate_counts, full_metrics, read_json, row_from_split, steering_fold,
    strict_key,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "experiment_outcome/final_project/multilayer_global"

# A configuration's total strength is distributed equally in L2 energy across
# its layers: each hook receives total_strength / sqrt(number_of_layers).
# This makes multi-layer candidates comparable to a one-layer intervention.
CONFIGS = (
    ("global_l18_a5", (18,), 5.0),
    ("global_l16_a5", (16,), 5.0),
    ("multi_16_18_s2p5", (16, 18), 2.5),
    ("multi_16_18_s3p5", (16, 18), 3.5),
    ("multi_16_18_s5", (16, 18), 5.0),
    ("multi_16_17_18_s2p5", (16, 17, 18), 2.5),
    ("multi_16_17_18_s3p5", (16, 17, 18), 3.5),
    ("multi_16_17_18_s5", (16, 17, 18), 5.0),
    ("multi_16_17_18_19_s2p5", (16, 17, 18, 19), 2.5),
    ("multi_16_17_18_19_s3p5", (16, 17, 18, 19), 3.5),
)
LAYERS = tuple(sorted({layer for _, values, _ in CONFIGS for layer in values}))


def config_payload(name: str, layers: tuple[int, ...], total_strength: float) -> dict[str, Any]:
    coefficient = total_strength / np.sqrt(len(layers))
    return {
        "name": name,
        "layers": list(layers),
        "total_strength": total_strength,
        "per_layer_coefficient": float(coefficient),
        "normalization": "unit direction per layer; equal coefficient; sum of coefficient^2 = total_strength^2",
    }


CONFIG_BY_NAME = {name: config_payload(name, layers, strength) for name, layers, strength in CONFIGS}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--strict-splits", type=Path, default=DEFAULT_STRICT)
    parser.add_argument("--steering-splits", type=Path, default=ge.DEFAULT_SPLITS)
    parser.add_argument("--dataset", type=Path, default=ms.DEFAULT_DATASET)
    parser.add_argument("--global-output", type=Path, default=ms.DEFAULT_OUTPUT)
    parser.add_argument("--baseline", type=Path, default=ge.DEFAULT_BASELINE)
    parser.add_argument("--model", type=Path, default=ge.DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--all-layer-scan", action="store_true", help="Strict development scan of each of the 32 individual encoder layers at alpha=5.")
    parser.add_argument("--smoke", action="store_true", help="Evaluate only Arabic fold 1, first 2 dev rows, first config.")
    return parser.parse_args()


def prediction_path(root: Path, accent: str, fold: int, config_name: str) -> Path:
    return root / "predictions" / accent / steering_fold(fold) / f"{config_name}.jsonl"


def vector_path(root: Path, accent: str, fold: int, layer: int) -> Path:
    return root / "vectors" / accent / steering_fold(fold) / "mean_shift_vectors" / f"audio_tower_layers_{layer}.npy"


def prepare_vectors(output: Path, strict: dict[str, Any], steering: dict[str, Any], dataset: dict[str, Any], global_output: Path):
    requested = {pair_id for accent in ACCENTS for fold in FOLDS for pair_id in steering[accent][steering_fold(fold)]["mean_shift_pair_ids"]}
    pairs = ms.build_pair_map(dataset, requested)
    manifest = read_json(global_output / "activation_cache/manifest.json")
    path_index = {path: index for index, path in enumerate(manifest["paths"])}
    cache = np.lib.format.open_memmap(global_output / "activation_cache/activations.float32.npy", mode="r")
    if cache.shape != tuple(manifest["shape"]):
        raise ValueError("activation cache mismatch")
    evidence = {}
    for accent in ACCENTS:
        for fold in FOLDS:
            fold_name = steering_fold(fold)
            part = strict["accents"][strict_key(accent, fold)]
            dev, test = part["validation"], part["test"]
            dev_sentences = {item["sentence_id"] for item in dev}
            dev_paths = {str(Path(item["audio"]).resolve()) for item in dev}
            test_sentences = {item["sentence_id"] for item in test}
            test_speakers = {item["speaker_id"] for item in test}
            dev_speakers = {item["speaker_id"] for item in dev}
            retained, removed = [], []
            for pair_id in steering[accent][fold_name]["mean_shift_pair_ids"]:
                pair = pairs[pair_id]
                path = str(Path(pair["accent"]["audio_path"]).resolve())
                sentence = Path(path).stem
                (removed if sentence in dev_sentences or path in dev_paths else retained).append(pair_id)
            vector_sentences = {Path(pairs[x]["accent"]["audio_path"]).stem for x in retained}
            vector_speakers = {pairs[x]["accent"]["speaker_id"] for x in retained}
            checks = {
                "test_vs_dev_speaker_overlap": sorted(test_speakers & dev_speakers),
                "test_vs_dev_sentence_overlap": sorted(test_sentences & dev_sentences),
                "test_vs_vector_speaker_overlap": sorted(test_speakers & vector_speakers),
                "test_vs_vector_sentence_overlap": sorted(test_sentences & vector_sentences),
                "dev_vs_vector_sentence_overlap": sorted(dev_sentences & vector_sentences),
            }
            if any(checks.values()) or len(retained) < 500:
                raise ValueError(f"invalid strict split {accent}/{fold_name}: {checks}, retained={len(retained)}")
            aidx = np.asarray([path_index[pairs[x]["accent"]["audio_path"]] for x in retained])
            sidx = np.asarray([path_index[pairs[x]["standard"]["audio_path"]] for x in retained])
            norms = {}
            for layer in LAYERS:
                vector = (np.mean(cache[sidx, layer], axis=0, dtype=np.float64) - np.mean(cache[aidx, layer], axis=0, dtype=np.float64)).astype(np.float32)
                atomic_npy(vector_path(output, accent, fold, layer), vector)
                norms[str(layer)] = float(np.linalg.norm(vector))
            evidence[f"{accent}/{fold_name}"] = {
                "held_out_test_speakers": sorted(test_speakers), "development_speakers": sorted(dev_speakers),
                "development_utterances": len(dev), "development_sentences": len(dev_sentences),
                "test_utterances": len(test), "test_sentences": len(test_sentences),
                "original_vector_pairs": len(steering[accent][fold_name]["mean_shift_pair_ids"]),
                "removed_validation_sentence_pairs": len(removed), "retained_vector_pairs": len(retained),
                "retained_vector_speakers": sorted(vector_speakers), "layers": list(LAYERS), "vector_norms": norms,
                "checks": checks,
            }
    atomic_json(output / "split_evidence.json", evidence)
    return evidence


def load_directions(output: Path, accent: str, fold: int, layers: list[int]):
    directions = {}
    for layer in layers:
        value = np.load(vector_path(output, accent, fold, layer))
        if value.shape != (1280,) or not np.isfinite(value).all():
            raise ValueError(f"invalid vector for {accent}/fold{fold}/layer{layer}")
        directions[layer] = value / max(float(np.linalg.norm(value)), 1e-8)
    return directions


def generate_batch(rows, model, processor, config, directions, args):
    audios = [ge.load_audio(row["audio_path"], args.sample_rate) for row in rows]
    inputs = processor(text=[ge.DEFAULT_PROMPT] * len(rows), audio=audios, sampling_rate=args.sample_rate, return_tensors="pt", padding=True).to(model.device)
    input_length = inputs.input_ids.shape[1]
    coefficient = config["per_layer_coefficient"]
    handles = []
    for layer in config["layers"]:
        module = model.audio_tower.layers[layer]
        direction = torch.from_numpy(directions[layer]).float().to(module.self_attn.q_proj.weight.device)
        def hook(_module, _inputs, out, direction=direction, coefficient=coefficient):
            hidden = out[0] if isinstance(out, tuple) else out
            patched = (hidden.float() + coefficient * direction).to(hidden.dtype)
            return (patched,) + out[1:] if isinstance(out, tuple) else patched
        handles.append(module.register_forward_hook(hook))
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    elapsed = time.perf_counter() - started
    hypotheses = processor.batch_decode(generated[:, input_length:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    result = []
    for row, hypothesis in zip(rows, hypotheses):
        hypothesis = hypothesis.strip()
        metrics = ge.utterance_metrics(row["reference"], hypothesis)
        result.append({
            **{key: row[key] for key in ("key", "accent", "fold", "speaker_id", "sentence_id", "audio_path", "reference", "baseline_hypothesis", "baseline_wer")},
            "steered_hypothesis": hypothesis, "steered_wer": metrics["wer"], "delta_wer": metrics["wer"] - row["baseline_wer"],
            "steered_word_hits": metrics["word_hits"], "steered_word_substitutions": metrics["word_substitutions"],
            "steered_word_deletions": metrics["word_deletions"], "steered_word_insertions": metrics["word_insertions"],
            "reference_words": metrics["reference_words"], "steered_exact_match": metrics["exact_match"],
            "generated_tokens": len(processor.tokenizer(hypothesis, add_special_tokens=False).input_ids),
            "hit_generation_cap": len(processor.tokenizer(hypothesis, add_special_tokens=False).input_ids) >= args.max_new_tokens - 1,
            "batch_size": len(rows), "batch_generation_seconds": round(elapsed, 6), "generated_utc": datetime.now(timezone.utc).isoformat(),
            "configuration": config["name"], "layers": config["layers"], "total_strength": config["total_strength"], "per_layer_coefficient": coefficient,
        })
    return result


def run_config(rows, model, processor, args, config, accent, fold, root):
    path = prediction_path(root, accent, fold, config["name"])
    existing = ge.read_jsonl(path)
    by_key = {row["key"]: row for row in existing}
    if len(by_key) != len(existing):
        raise ValueError(f"duplicate predictions in {path}")
    pending = [row for row in rows if row["key"] not in by_key]
    if not pending:
        return
    directions = load_directions(args.output, accent, fold, config["layers"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for start in tqdm(range(0, len(pending), args.batch_size), desc=f"{accent} f{fold} {config['name']}", leave=False):
            for prediction in generate_batch(pending[start : start + args.batch_size], model, processor, config, directions, args):
                handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                handle.flush()


def development_select(output, strict, model, processor, args, configs):
    selection = {}
    for accent in ACCENTS:
        for fold in FOLDS:
            rows = [row_from_split(item, accent, fold) for item in strict["accents"][strict_key(accent, fold)]["validation"]]
            for config in configs:
                run_config(rows, model, processor, args, config, accent, fold, output / "development")
            scores = []
            expected = {row["key"] for row in rows}
            for config in configs:
                generated = ge.read_jsonl(prediction_path(output / "development", accent, fold, config["name"]))
                if {row["key"] for row in generated} != expected:
                    raise RuntimeError(f"incomplete dev output for {accent}/fold{fold}/{config['name']}")
                scores.append({"configuration": config["name"], **candidate_counts(generated)})
            # Predeclared deterministic tie break favours less complex, lower-strength steering.
            best = min(scores, key=lambda item: (item["corpus_wer"], len(CONFIG_BY_NAME[item["configuration"]]["layers"]), CONFIG_BY_NAME[item["configuration"]]["total_strength"], item["configuration"]))
            selection[f"{accent}/{steering_fold(fold)}"] = {"selected_configuration": best["configuration"], "selection_metric": "development_corpus_wer", "tie_break": "WER, fewer_layers, lower_total_strength, name", "development_scores": scores}
    atomic_json(output / "multilayer_selection.json", selection)
    return selection


def evaluate_test(output, baseline, selection, model, processor, args):
    for accent in ACCENTS:
        for fold in FOLDS:
            config = CONFIG_BY_NAME[selection[f"{accent}/{steering_fold(fold)}"]["selected_configuration"]]
            run_config(baseline_test_rows(baseline, accent, fold), model, processor, args, config, accent, fold, output / "heldout_test")


def summarize(output, baseline, selection, global_output):
    baseline_by_key = {row["key"]: row for row in baseline}
    all_references, all_baseline, all_global, all_multi = [], {}, {}, {}
    fold_rows = []
    for accent in ACCENTS:
        for fold in FOLDS:
            refs = baseline_test_rows(baseline, accent, fold)
            config_name = selection[f"{accent}/{steering_fold(fold)}"]["selected_configuration"]
            multi = ge.read_jsonl(prediction_path(output / "heldout_test", accent, fold, config_name))
            global_rows = ge.read_jsonl(global_output / "full_test_l18_a5/predictions" / accent / steering_fold(fold) / "layer_18_alpha_5.jsonl")
            if {row["key"] for row in multi} != {row["key"] for row in refs}:
                raise RuntimeError(f"incomplete test output for {accent}/fold{fold}")
            multi_h = {row["key"]: row["steered_hypothesis"] for row in multi}
            global_h = {row["key"]: row["steered_hypothesis"] for row in global_rows}
            baseline_h = {row["key"]: baseline_by_key[row["key"]]["hypothesis"] for row in refs}
            metrics = {"baseline": full_metrics(refs, baseline_h), "global_l18_a5": full_metrics(refs, global_h), "multilayer": full_metrics(refs, multi_h)}
            fold_rows.append({"accent": accent, "fold": steering_fold(fold), "test_speaker": refs[0]["speaker_id"], "selected_configuration": config_name, **{f"{system}_{key}": value for system, values in metrics.items() for key, value in values.items()}})
            all_references.extend(refs); all_baseline.update(baseline_h); all_global.update(global_h); all_multi.update(multi_h)
    overall = {"baseline": full_metrics(all_references, all_baseline), "global_l18_a5": full_metrics(all_references, all_global), "multilayer": full_metrics(all_references, all_multi)}
    accent_rows = []
    for accent in ACCENTS:
        refs = [row for row in all_references if row["accent"] == accent]
        accent_rows.append({"accent": accent, **{f"{system}_{key}": value for system, hypotheses in (("baseline", all_baseline), ("global_l18_a5", all_global), ("multilayer", all_multi)) for key, value in full_metrics(refs, hypotheses).items()}})
    for filename, rows in (("multilayer_results.csv", fold_rows), ("per_accent_results.csv", accent_rows)):
        with (output / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    atomic_json(output / "summary.json", {"overall": overall, "per_accent": accent_rows, "per_fold": fold_rows})


def main():
    global CONFIG_BY_NAME, LAYERS
    args = parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    started, started_utc = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    strict, steering, dataset = read_json(args.strict_splits), read_json(args.steering_splits), read_json(args.dataset)
    baseline = ge.read_jsonl(args.baseline)
    if args.all_layer_scan:
        CONFIG_BY_NAME = {
            f"global_l{layer:02d}_a5": config_payload(f"global_l{layer:02d}_a5", (layer,), 5.0)
            for layer in range(32)
        }
        LAYERS = tuple(range(32))
    configs = [CONFIG_BY_NAME[name] for name in CONFIG_BY_NAME]
    if args.smoke:
        configs = configs[:1]
    evidence = prepare_vectors(args.output, strict, steering, dataset, args.global_output)
    model_args = SimpleNamespace(model=args.model, output=args.output, sample_rate=16000, max_new_tokens=50, batch_size=args.batch_size, max_memory_per_gpu="9GiB", cpu_memory="64GiB")
    model, processor = ge.load_model(model_args)
    if args.smoke:
        rows = [row_from_split(item, "arabic", 1) for item in strict["accents"][strict_key("arabic", 1)]["validation"][:2]]
        run_config(rows, model, processor, model_args, configs[0], "arabic", 1, args.output / "smoke")
        print("smoke complete")
        return
    selection = development_select(args.output, strict, model, processor, model_args, configs)
    evaluate_test(args.output, baseline, selection, model, processor, model_args)
    summarize(args.output, baseline, selection, args.global_output)
    manifest = {"started_utc": started_utc, "finished_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.perf_counter()-started, "model": str(args.model.resolve()), "strict_splits": str(args.strict_splits.resolve()), "steering_splits": str(args.steering_splits.resolve()), "baseline": str(args.baseline.resolve()), "global_output": str(args.global_output.resolve()), "candidate_configurations": list(CONFIG_BY_NAME.values()), "selection_metric": "development_corpus_wer", "test_transcripts_used_for_selection": False, "test_phone_labels_used": False, "folds": evidence}
    atomic_json(args.output / "run_manifest.json", manifest)
    for name, values in read_json(args.output / "summary.json")["overall"].items():
        print(f"{name}: WER={100*values['corpus_wer']:.3f}% CER={100*values['cer']:.3f}% exact={values['exact_matches']}")


if __name__ == "__main__":
    main()
