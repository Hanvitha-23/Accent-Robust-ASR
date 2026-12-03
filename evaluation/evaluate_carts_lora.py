#!/usr/bin/env python3
"""Strict development selection and held-out evaluation for CARTS-LoRA.

The base Qwen2-Audio model is loaded once, all 12 fold-specific LoRA adapters
are attached, and CARTS is evaluated with accent-pooled development selection.
No held-out transcript, phone label, or test WER is used for selection.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from peft import PeftModel
from tqdm import tqdm

import carts_transport as carts
import evaluate_l2arctic_global_steering as ge
from evaluate_l2arctic_adaptive_alpha import (
    ACCENTS, FOLDS, atomic_json, baseline_test_rows, candidate_counts,
    full_metrics, read_json, row_from_split, steering_fold, strict_key,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "experiment_outcome/carts_asr"
DEFAULT_STRICT = ROOT / "finetune/data/l2arctic_strict_aligned_splits.json"
DEFAULT_LORA = ROOT / "experiment_outcome/finetune/l2arctic_all_layers_2080ti"


def make_config(name, layers, strength, kind="carts", temperature=1.0):
    coefficient = strength / math.sqrt(max(len(layers), 1))
    return {
        "name": name,
        "kind": kind,
        "layers": list(layers),
        "total_strength": float(strength),
        "per_layer_coefficient": float(coefficient),
        "temperature": float(temperature),
        "fallback": "identity" if kind.startswith("carts") else "none",
    }


CONFIGS = (
    make_config("lora_only", (), 0.0, kind="none"),
    make_config("carts_l17_s0p5", (17,), 0.5),
    make_config("carts_l17_s1", (17,), 1.0),
    make_config("carts_l17_s2", (17,), 2.0),
    make_config("carts_l1619_s0p5", (16, 17, 18, 19), 0.5),
    make_config("carts_l1619_s1", (16, 17, 18, 19), 1.0),
    make_config("carts_l1619_s2", (16, 17, 18, 19), 2.0),
    # Conditional-only transport: LoRA retains its learned canonical shift and
    # CARTS contributes only the local component beyond the global direction.
    make_config("cartsres_l17_s0p5", (17,), 0.5, kind="carts_residual"),
    make_config("cartsres_l17_s1", (17,), 1.0, kind="carts_residual"),
    make_config("cartsres_l1619_s0p5", (16, 17, 18, 19), 0.5, kind="carts_residual"),
    make_config("cartsres_l1619_s1", (16, 17, 18, 19), 1.0, kind="carts_residual"),
    # Fixed-direction control, evaluated but excluded from proposed-method
    # selection so it cannot be mislabeled as CARTS.
    make_config("global_l17_s1_control", (17,), 1.0, kind="global"),
)
CONFIG_BY_NAME = {config["name"]: config for config in CONFIGS}
SELECTABLE = tuple(name for name in CONFIG_BY_NAME if name != "global_l17_s1_control")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--strict-splits", type=Path, default=DEFAULT_STRICT)
    parser.add_argument("--baseline", type=Path, default=ge.DEFAULT_BASELINE)
    parser.add_argument("--model", type=Path, default=ge.DEFAULT_MODEL)
    parser.add_argument("--lora-root", type=Path, default=DEFAULT_LORA)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--development-only", action="store_true")
    return parser.parse_args()


def fold_label(accent: str, fold: int) -> str:
    return f"{accent}_fold{fold}"


def prediction_path(root: Path, accent: str, fold: int, config: str) -> Path:
    return root / "predictions" / accent / steering_fold(fold) / f"{config}.jsonl"


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def audio_tower(model):
    current = model
    for path in (
        ("base_model", "model", "audio_tower"),
        ("model", "audio_tower"),
        ("audio_tower",),
    ):
        current = model
        try:
            for name in path:
                current = getattr(current, name)
            return current
        except AttributeError:
            continue
    raise AttributeError("Could not resolve Qwen2-Audio audio_tower through PEFT wrapper")


def load_model_and_adapters(args):
    base, processor = ge.load_model(SimpleNamespace(
        model=args.model, max_memory_per_gpu="9GiB", cpu_memory="64GiB"
    ))
    first_name = fold_label(ACCENTS[0], FOLDS[0])
    first_path = args.lora_root / first_name
    model = PeftModel.from_pretrained(
        base, first_path, adapter_name=first_name, is_trainable=False
    )
    for accent in ACCENTS:
        for fold in FOLDS:
            name = fold_label(accent, fold)
            path = args.lora_root / name
            if not (path / "adapter_model.safetensors").exists():
                raise FileNotFoundError(f"Missing LoRA adapter: {path}")
            if name != first_name:
                model.load_adapter(path, adapter_name=name, is_trainable=False)
    model.eval()
    return model, processor


def valid_frame_mask(audios, tower, processor, device):
    features = processor.feature_extractor(
        audios, sampling_rate=16000, return_tensors="pt",
        padding=True, return_attention_mask=True,
    )
    lengths, _ = tower._get_feat_extract_output_lengths(
        features.attention_mask.sum(-1).to(tower.device)
    )
    return lengths.to(device)


def load_artifacts(output: Path, accent: str, fold: int, layers, tower):
    result = {}
    for layer in layers:
        device = tower.layers[layer].self_attn.q_proj.weight.device
        path = output / "fold_artifacts" / accent / steering_fold(fold) / f"layer_{layer}.npz"
        result[layer] = carts.TorchTransport.load(path, device)
    return result


def generate_batch(rows, model, processor, config, artifacts, args):
    audios = [ge.load_audio(row["audio_path"], 16000) for row in rows]
    inputs = processor(
        text=[ge.DEFAULT_PROMPT] * len(rows), audio=audios, sampling_rate=16000,
        return_tensors="pt", padding=True,
    ).to(model.device)
    input_length = inputs.input_ids.shape[1]
    tower = audio_tower(model)
    handles = []
    gate_values = []
    distance_values = []

    if config["kind"] != "none":
        for layer_index in config["layers"]:
            layer = tower.layers[layer_index]
            device = layer.self_attn.q_proj.weight.device
            lengths = valid_frame_mask(audios, tower, processor, device)
            artifact = artifacts[layer_index]

            def hook(_module, _inputs, output, *, art=artifact, lens=lengths):
                hidden = output[0] if isinstance(output, tuple) else output
                original = hidden.float()
                pooled = original.mean(dim=1)
                if config["kind"].startswith("carts"):
                    direction, gate, _probabilities, distance = art.route(
                        pooled, config["temperature"]
                    )
                    if config["kind"] == "carts_residual":
                        direction = direction.float() - art.global_direction.float()
                else:
                    direction = art.global_direction.expand(len(rows), -1)
                    gate = torch.ones(len(rows), device=hidden.device, dtype=hidden.dtype)
                    distance = torch.zeros(len(rows), device=hidden.device)
                gate_values.append(gate.detach().float().cpu())
                distance_values.append(distance.detach().float().cpu())
                positions = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
                active = (positions < lens.to(hidden.device).unsqueeze(1)).unsqueeze(-1)
                delta = (
                    config["per_layer_coefficient"]
                    * gate.float().view(-1, 1, 1)
                    * direction.float().view(len(rows), 1, -1)
                )
                patched = torch.where(active, original + delta, original).to(hidden.dtype)
                return (patched,) + output[1:] if isinstance(output, tuple) else patched

            handles.append(layer.register_forward_hook(hook))

    started = time.perf_counter()
    try:
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens,
                do_sample=False, num_beams=1,
            )
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    elapsed = time.perf_counter() - started
    hypotheses = processor.batch_decode(
        generated[:, input_length:], skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    if gate_values:
        gates = torch.stack(gate_values, dim=1).mean(dim=1).numpy()
        distances = torch.stack(distance_values, dim=1).mean(dim=1).numpy()
    else:
        gates = np.zeros(len(rows), dtype=np.float32)
        distances = np.zeros(len(rows), dtype=np.float32)

    result = []
    for row, hypothesis, gate, distance in zip(rows, hypotheses, gates, distances):
        hypothesis = hypothesis.strip()
        metric = ge.utterance_metrics(row["reference"], hypothesis)
        tokens = len(processor.tokenizer(
            hypothesis, add_special_tokens=False
        ).input_ids)
        result.append({
            **{key: row[key] for key in (
                "key", "accent", "fold", "speaker_id", "sentence_id",
                "audio_path", "reference", "baseline_hypothesis", "baseline_wer",
            )},
            "steered_hypothesis": hypothesis,
            "steered_wer": metric["wer"],
            "delta_wer": metric["wer"] - row["baseline_wer"],
            "steered_word_hits": metric["word_hits"],
            "steered_word_substitutions": metric["word_substitutions"],
            "steered_word_deletions": metric["word_deletions"],
            "steered_word_insertions": metric["word_insertions"],
            "reference_words": metric["reference_words"],
            "steered_exact_match": metric["exact_match"],
            "generated_tokens": tokens,
            "hit_generation_cap": tokens >= args.max_new_tokens - 1,
            "batch_size": len(rows),
            "batch_generation_seconds": round(elapsed, 6),
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "configuration": config["name"],
            "carts_mean_gate": float(gate),
            "carts_mean_ood_distance": float(distance),
            "test_labels_used_at_inference": False,
        })
    return result


def run_config(rows, model, processor, config, accent, fold, output_root, artifact_root, args):
    path = prediction_path(output_root, accent, fold, config["name"])
    existing = read_jsonl(path)
    by_key = {row["key"]: row for row in existing}
    if len(by_key) != len(existing):
        raise ValueError(f"Duplicate prediction keys in {path}")
    pending = [row for row in rows if row["key"] not in by_key]
    if not pending:
        return
    tower = audio_tower(model)
    artifacts = load_artifacts(artifact_root, accent, fold, config["layers"], tower)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for start in tqdm(
            range(0, len(pending), args.batch_size),
            desc=f"{accent} f{fold} {config['name']}", leave=False,
        ):
            batch = pending[start:start + args.batch_size]
            for result in generate_batch(batch, model, processor, config, artifacts, args):
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()


def development(model, processor, strict, args):
    fold_scores = {}
    for accent in ACCENTS:
        for fold in FOLDS:
            model.set_adapter(fold_label(accent, fold))
            rows = [
                row_from_split(item, accent, fold)
                for item in strict["accents"][strict_key(accent, fold)]["validation"]
            ]
            for config in CONFIGS:
                run_config(
                    rows, model, processor, config, accent, fold,
                    args.output / "development", args.output, args,
                )
            expected = {row["key"] for row in rows}
            scores = []
            for config in CONFIGS:
                generated = read_jsonl(prediction_path(
                    args.output / "development", accent, fold, config["name"]
                ))
                if {row["key"] for row in generated} != expected:
                    raise RuntimeError(f"Incomplete development condition {accent}/{fold}/{config['name']}")
                counts = candidate_counts(generated)
                counts["mean_gate"] = float(np.mean([
                    row["carts_mean_gate"] for row in generated
                ]))
                scores.append({"configuration": config["name"], **counts})
            fold_scores[f"{accent}/{steering_fold(fold)}"] = scores

    # Pool integer error/reference counts over all four folds of an accent.
    selection = {}
    for accent in ACCENTS:
        pooled = []
        for name in CONFIG_BY_NAME:
            rows = [
                next(row for row in fold_scores[f"{accent}/{steering_fold(fold)}"]
                     if row["configuration"] == name)
                for fold in FOLDS
            ]
            errors = sum(row["word_errors"] for row in rows)
            words = sum(row["reference_words"] for row in rows)
            pooled.append({
                "configuration": name,
                "utterances": sum(row["utterances"] for row in rows),
                "word_errors": errors,
                "reference_words": words,
                "corpus_wer": errors / words,
                "exact_matches": sum(row["exact_matches"] for row in rows),
                "mean_gate": float(np.mean([row["mean_gate"] for row in rows])),
            })
        eligible = [row for row in pooled if row["configuration"] in SELECTABLE]
        best = min(eligible, key=lambda row: (
            row["corpus_wer"],
            CONFIG_BY_NAME[row["configuration"]]["total_strength"],
            len(CONFIG_BY_NAME[row["configuration"]]["layers"]),
            row["configuration"],
        ))
        selection[accent] = {
            "selected_configuration": best["configuration"],
            "selection_metric": "accent-pooled development corpus WER",
            "test_metrics_used": False,
            "pooled_development_scores": pooled,
        }
    atomic_json(args.output / "carts_selection.json", selection)
    atomic_json(args.output / "development_fold_scores.json", fold_scores)
    return selection


def existing_lora_hypotheses(strict, lora_root):
    result = {}
    for accent in ACCENTS:
        for fold in FOLDS:
            name = strict_key(accent, fold).replace("/", "__")
            path = lora_root / fold_label(accent, fold) / "eval_full" / f"eval_{name}_finetuned.json"
            values = read_json(path)["per_sample"]
            rows = sorted(
                [row_from_split(item, accent, fold) for item in strict["accents"][strict_key(accent, fold)]["test"]],
                key=lambda row: row["key"],
            )
            # evaluate.py preserves split JSON order, whereas the final strict
            # evaluator uses key order. Match by reference and original order.
            original_rows = [
                row_from_split(item, accent, fold)
                for item in strict["accents"][strict_key(accent, fold)]["test"]
            ]
            if len(values) != len(original_rows):
                raise ValueError(f"LoRA result length mismatch in {path}")
            for row, value in zip(original_rows, values):
                if ge.utterance_metrics(value["reference"], row["reference"])["wer"] != 0.0:
                    raise ValueError(f"LoRA reference mismatch in {path}")
                result[row["key"]] = value["prediction"]
    return result


def heldout(model, processor, strict, baseline, selection, args):
    for accent in ACCENTS:
        config = CONFIG_BY_NAME[selection[accent]["selected_configuration"]]
        for fold in FOLDS:
            model.set_adapter(fold_label(accent, fold))
            rows = baseline_test_rows(baseline, accent, fold)
            run_config(
                rows, model, processor, config, accent, fold,
                args.output / "heldout_test", args.output, args,
            )


def summarize(strict, baseline, selection, args):
    reference_rows = []
    selected_hypotheses = {}
    per_fold = []
    for accent in ACCENTS:
        config = selection[accent]["selected_configuration"]
        for fold in FOLDS:
            rows = baseline_test_rows(baseline, accent, fold)
            generated = read_jsonl(prediction_path(
                args.output / "heldout_test", accent, fold, config
            ))
            hypotheses = {row["key"]: row["steered_hypothesis"] for row in generated}
            if set(hypotheses) != {row["key"] for row in rows}:
                raise RuntimeError(f"Incomplete held-out result {accent}/{fold}/{config}")
            metrics = full_metrics(rows, hypotheses)
            per_fold.append({
                "accent": accent, "fold": steering_fold(fold),
                "speaker_id": rows[0]["speaker_id"],
                "configuration": config, **metrics,
                "mean_gate": float(np.mean([row["carts_mean_gate"] for row in generated])),
            })
            reference_rows.extend(rows)
            selected_hypotheses.update(hypotheses)

    base_hyp = {row["key"]: row["baseline_hypothesis"] for row in reference_rows}
    lora_hyp = existing_lora_hypotheses(strict, args.lora_root)
    overall = {
        "baseline": full_metrics(reference_rows, base_hyp),
        "lora": full_metrics(reference_rows, lora_hyp),
        "carts_lora": full_metrics(reference_rows, selected_hypotheses),
    }
    per_accent = []
    for accent in ACCENTS:
        rows = [row for row in reference_rows if row["accent"] == accent]
        per_accent.append({
            "accent": accent,
            **{f"{system}_{key}": value
               for system, hypotheses in (
                   ("baseline", base_hyp), ("lora", lora_hyp),
                   ("carts_lora", selected_hypotheses),
               )
               for key, value in full_metrics(rows, hypotheses).items()},
        })
    atomic_json(args.output / "summary.json", {
        "overall": overall, "per_accent": per_accent, "per_fold": per_fold,
    })
    for path, rows in (
        (args.output / "carts_results.csv", per_fold),
        (args.output / "per_accent_results.csv", per_accent),
    ):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    return overall


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not (args.output / "preparation_manifest.json").exists():
        raise FileNotFoundError("Run prepare_carts_transport.py first")
    strict = read_json(args.strict_splits)
    baseline = ge.read_jsonl(args.baseline)
    started = time.perf_counter()
    model, processor = load_model_and_adapters(args)
    if args.smoke:
        accent, fold = "arabic", 1
        model.set_adapter(fold_label(accent, fold))
        rows = [row_from_split(item, accent, fold) for item in strict["accents"][strict_key(accent, fold)]["validation"][:2]]
        run_config(rows, model, processor, CONFIG_BY_NAME["carts_l1619_s1"], accent, fold,
                   args.output / "smoke", args.output, args)
        print("CARTS-LoRA smoke test complete")
        return
    selection = development(model, processor, strict, args)
    if args.development_only:
        print(json.dumps(selection, indent=2)); return
    heldout(model, processor, strict, baseline, selection, args)
    overall = summarize(strict, baseline, selection, args)
    atomic_json(args.output / "run_manifest.json", {
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "method": "CARTS-LoRA canonical residual modes with safe identity fallback",
        "candidate_configurations": list(CONFIGS),
        "selection": "accent-pooled strict development WER",
        "test_metrics_used_for_selection": False,
        "test_transcripts_or_phone_labels_used_at_inference": False,
        "lora_root": str(args.lora_root.resolve()),
        "model": str(args.model.resolve()),
    })
    for name, metrics in overall.items():
        print(f"{name}: WER={100*metrics['corpus_wer']:.3f}% CER={100*metrics['cer']:.3f}% exact={metrics['exact_matches']}")


if __name__ == "__main__":
    main()
