#!/usr/bin/env python3
"""Leakage-free fold-adaptive global steering strength for L2-ARCTIC.

For every strict leave-speaker-and-sentence-out fold, this script:

1. reserves the existing strict validation partition for alpha selection;
2. removes every validation sentence from mean-shift estimation;
3. recomputes layer-18 vectors from the existing activation cache;
4. evaluates a fixed alpha grid on validation speech;
5. freezes the best corpus-WER alpha and evaluates the held-out test speaker.

Outputs are deterministic, resumable, and isolated from previous experiments.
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

import compute_l2arctic_mean_shifts as ms
import evaluate_l2arctic_global_steering as ge
from evaluate_l2arctic_baseline import utterance_metrics


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "experiment_outcome/linguistic_steering_improvements/adaptive_alpha"
DEFAULT_STRICT = ROOT / "finetune/data/l2arctic_strict_aligned_splits.json"
DEFAULT_ALPHAS = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 7.5)
ACCENTS = ("arabic", "hindi", "spanish")
FOLDS = (1, 2, 3, 4)
LAYER = 18


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, path)


def atomic_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, value)
    os.replace(temporary, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_alphas(value: str) -> list[float]:
    result = [float(item.strip()) for item in value.split(",") if item.strip()]
    if len(result) != len(set(result)) or not result or 0.0 not in result or 5.0 not in result:
        raise ValueError("alpha grid must be unique and contain 0 and 5")
    return result


def strict_key(accent: str, fold: int) -> str:
    return f"{accent}/leave_both_fold{fold}"


def steering_fold(fold: int) -> str:
    return f"leave_both_fold{fold}"


def row_from_split(item: dict[str, Any], accent: str, fold: int) -> dict[str, Any]:
    path = str(Path(item["audio"]).resolve())
    return {
        "key": f"{accent}|{steering_fold(fold)}|{path}",
        "accent": accent,
        "fold": steering_fold(fold),
        "speaker_id": item["speaker_id"],
        "sentence_id": item["sentence_id"],
        "audio_path": path,
        "reference": item["text"],
        # ge.run_combo requires these fields. Selection metrics are computed
        # directly from each generated condition, so placeholders cannot bias it.
        "baseline_hypothesis": "",
        "baseline_wer": 0.0,
        "baseline_word_hits": 0,
        "baseline_word_substitutions": 0,
        "baseline_word_deletions": 0,
        "baseline_word_insertions": 0,
        "reference_words": len(ge.utterance_metrics(item["text"], "")["reference_normalized"].split()),
        "audio_seconds": 0.0,
        "stratum": "strict_validation",
    }


def baseline_test_rows(baseline: list[dict[str, Any]], accent: str, fold: int) -> list[dict[str, Any]]:
    name = steering_fold(fold)
    rows = []
    for item in baseline:
        if item["accent"] != accent or item["fold"] != name:
            continue
        rows.append(
            {
                "key": item["key"],
                "accent": accent,
                "fold": name,
                "speaker_id": item["speaker_id"],
                "sentence_id": item["sentence_id"],
                "audio_path": item["audio_path"],
                "reference": item["reference"],
                "baseline_hypothesis": item["hypothesis"],
                "baseline_wer": item["wer"],
                "baseline_word_hits": item["word_hits"],
                "baseline_word_substitutions": item["word_substitutions"],
                "baseline_word_deletions": item["word_deletions"],
                "baseline_word_insertions": item["word_insertions"],
                "reference_words": item["reference_words"],
                "audio_seconds": item["audio_seconds"],
                "stratum": "strict_test",
            }
        )
    return sorted(rows, key=lambda row: row["key"])


def candidate_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    substitutions = sum(row["steered_word_substitutions"] for row in rows)
    deletions = sum(row["steered_word_deletions"] for row in rows)
    insertions = sum(row["steered_word_insertions"] for row in rows)
    references = sum(row["reference_words"] for row in rows)
    return {
        "utterances": len(rows),
        "word_errors": substitutions + deletions + insertions,
        "reference_words": references,
        "corpus_wer": (substitutions + deletions + insertions) / references,
        "macro_wer": float(np.mean([row["steered_wer"] for row in rows])),
        "exact_matches": sum(bool(row["steered_exact_match"]) for row in rows),
    }


def full_metrics(reference_rows: list[dict[str, Any]], hypothesis_by_key: dict[str, str]) -> dict[str, Any]:
    word_errors = reference_words = char_errors = reference_chars = exact = 0
    utterance_wers: list[float] = []
    for row in reference_rows:
        metrics = utterance_metrics(row["reference"], hypothesis_by_key[row["key"]])
        word_errors += metrics["word_substitutions"] + metrics["word_deletions"] + metrics["word_insertions"]
        reference_words += metrics["reference_words"]
        char_errors += metrics["char_substitutions"] + metrics["char_deletions"] + metrics["char_insertions"]
        reference_chars += metrics["reference_chars_no_spaces"]
        exact += int(metrics["exact_match"])
        utterance_wers.append(metrics["wer"])
    return {
        "utterances": len(reference_rows),
        "word_errors": word_errors,
        "reference_words": reference_words,
        "corpus_wer": word_errors / reference_words,
        "macro_wer": float(np.mean(utterance_wers)),
        "char_errors": char_errors,
        "reference_chars": reference_chars,
        "cer": char_errors / reference_chars,
        "exact_matches": exact,
    }


def prepare_vectors(
    output: Path,
    strict: dict[str, Any],
    steering: dict[str, Any],
    dataset: dict[str, Any],
    global_output: Path,
) -> dict[str, Any]:
    requested = {
        pair_id
        for accent in ACCENTS
        for fold in FOLDS
        for pair_id in steering[accent][steering_fold(fold)]["mean_shift_pair_ids"]
    }
    pairs = ms.build_pair_map(dataset, requested)
    cache_manifest = read_json(global_output / "activation_cache/manifest.json")
    path_to_index = {path: index for index, path in enumerate(cache_manifest["paths"])}
    activations = np.lib.format.open_memmap(global_output / "activation_cache/activations.float32.npy", mode="r")
    if activations.shape != tuple(cache_manifest["shape"]):
        raise ValueError("global activation cache shape does not match its manifest")

    evidence: dict[str, Any] = {}
    for accent in ACCENTS:
        for fold in FOLDS:
            fold_name = steering_fold(fold)
            strict_part = strict["accents"][strict_key(accent, fold)]
            source = steering[accent][fold_name]
            dev = strict_part["validation"]
            test = strict_part["test"]
            dev_sentences = {item["sentence_id"] for item in dev}
            dev_paths = {str(Path(item["audio"]).resolve()) for item in dev}
            test_sentences = {item["sentence_id"] for item in test}
            test_speakers = {item["speaker_id"] for item in test}
            dev_speakers = {item["speaker_id"] for item in dev}

            retained_ids = []
            removed_ids = []
            for pair_id in source["mean_shift_pair_ids"]:
                pair = pairs[pair_id]
                sentence = Path(pair["accent"]["audio_path"]).stem
                accent_path = str(Path(pair["accent"]["audio_path"]).resolve())
                if sentence in dev_sentences or accent_path in dev_paths:
                    removed_ids.append(pair_id)
                else:
                    retained_ids.append(pair_id)
            vector_sentences = {Path(pairs[pair_id]["accent"]["audio_path"]).stem for pair_id in retained_ids}
            vector_speakers = {pairs[pair_id]["accent"]["speaker_id"] for pair_id in retained_ids}

            checks = {
                "test_vs_dev_speaker_overlap": sorted(test_speakers & dev_speakers),
                "test_vs_dev_sentence_overlap": sorted(test_sentences & dev_sentences),
                "test_vs_vector_speaker_overlap": sorted(test_speakers & vector_speakers),
                "test_vs_vector_sentence_overlap": sorted(test_sentences & vector_sentences),
                "dev_vs_vector_sentence_overlap": sorted(dev_sentences & vector_sentences),
            }
            if any(checks.values()):
                raise ValueError(f"leakage check failed for {accent}/{fold_name}: {checks}")
            if len(retained_ids) < 500:
                raise ValueError(f"too few retained pairs for {accent}/{fold_name}: {len(retained_ids)}")

            accent_indices = np.asarray([path_to_index[pairs[p]["accent"]["audio_path"]] for p in retained_ids])
            standard_indices = np.asarray([path_to_index[pairs[p]["standard"]["audio_path"]] for p in retained_ids])
            direction = (
                np.mean(activations[standard_indices, LAYER], axis=0, dtype=np.float64)
                - np.mean(activations[accent_indices, LAYER], axis=0, dtype=np.float64)
            ).astype(np.float32)
            vector_path = output / "vectors" / accent / fold_name / "mean_shift_vectors" / f"audio_tower_layers_{LAYER}.npy"
            atomic_npy(vector_path, direction)

            key = f"{accent}/{fold_name}"
            evidence[key] = {
                "held_out_test_speakers": sorted(test_speakers),
                "development_speakers": sorted(dev_speakers),
                "development_utterances": len(dev),
                "development_sentences": len(dev_sentences),
                "test_utterances": len(test),
                "test_sentences": len(test_sentences),
                "original_vector_pairs": len(source["mean_shift_pair_ids"]),
                "removed_validation_sentence_pairs": len(removed_ids),
                "retained_vector_pairs": len(retained_ids),
                "retained_vector_speakers": sorted(vector_speakers),
                "vector_norm": float(np.linalg.norm(direction)),
                "checks": checks,
            }
    atomic_json(output / "split_evidence.json", evidence)
    return evidence


def make_ge_args(model: Path, vectors: Path, output: Path, batch_size: int, bootstrap: int) -> SimpleNamespace:
    return SimpleNamespace(
        model=model,
        vectors_base=vectors,
        output_dir=output,
        sample_rate=16_000,
        max_new_tokens=50,
        batch_size=batch_size,
        max_memory_per_gpu="9GiB",
        cpu_memory="64GiB",
        bootstrap_samples=bootstrap,
    )


def dev_prediction_path(output: Path, accent: str, fold: int, alpha: float) -> Path:
    return ge.combo_path(output / "development", accent, fold, LAYER, alpha)


def test_prediction_path(output: Path, accent: str, fold: int, alpha: float) -> Path:
    return ge.combo_path(output / "heldout_test", accent, fold, LAYER, alpha)


def run_development(
    output: Path,
    strict: dict[str, Any],
    alphas: list[float],
    model_path: Path,
    batch_size: int,
    bootstrap: int,
) -> tuple[dict[str, Any], Any, Any]:
    args = make_ge_args(model_path, output / "vectors", output / "development", batch_size, bootstrap)
    model, processor = ge.load_model(args)
    selection: dict[str, Any] = {}
    for accent in ACCENTS:
        for fold in FOLDS:
            dev_rows = [row_from_split(item, accent, fold) for item in strict["accents"][strict_key(accent, fold)]["validation"]]
            for alpha in alphas:
                ge.run_combo(dev_rows, model, processor, args, accent, fold, LAYER, alpha)
            scores = []
            for alpha in alphas:
                generated = ge.read_jsonl(dev_prediction_path(output, accent, fold, alpha))
                expected = {row["key"] for row in dev_rows}
                if {row["key"] for row in generated} != expected:
                    raise RuntimeError(f"incomplete development predictions for {accent}/fold{fold}/alpha{alpha}")
                scores.append({"alpha": alpha, **candidate_counts(generated)})
            # Predeclared deterministic tie break: lowest corpus WER, then lower alpha.
            best = min(scores, key=lambda row: (row["corpus_wer"], row["alpha"]))
            selection[f"{accent}/{steering_fold(fold)}"] = {
                "selected_alpha": best["alpha"],
                "selection_metric": "development_corpus_wer",
                "tie_break": "lower_alpha",
                "development_scores": scores,
            }
    atomic_json(output / "adaptive_alpha_selection.json", selection)
    return selection, model, processor


def run_test(
    output: Path,
    baseline: list[dict[str, Any]],
    selection: dict[str, Any],
    model: Any,
    processor: Any,
    model_path: Path,
    batch_size: int,
    bootstrap: int,
) -> None:
    args = make_ge_args(model_path, output / "vectors", output / "heldout_test", batch_size, bootstrap)
    for accent in ACCENTS:
        for fold in FOLDS:
            alpha = float(selection[f"{accent}/{steering_fold(fold)}"]["selected_alpha"])
            rows = baseline_test_rows(baseline, accent, fold)
            if not rows:
                raise ValueError(f"no baseline test rows for {accent}/fold{fold}")
            ge.run_combo(rows, model, processor, args, accent, fold, LAYER, alpha)


def fixed_global_rows(global_output: Path, accent: str, fold: int) -> list[dict[str, Any]]:
    return ge.read_jsonl(
        global_output / "full_test_l18_a5/predictions" / accent / steering_fold(fold) / "layer_18_alpha_5.jsonl"
    )


def summarize(
    output: Path,
    baseline: list[dict[str, Any]],
    selection: dict[str, Any],
    global_output: Path,
) -> None:
    baseline_by_key = {row["key"]: row for row in baseline}
    fold_rows = []
    combined = {"baseline": {}, "global_alpha5": {}, "adaptive_alpha": {}}
    for accent in ACCENTS:
        for fold in FOLDS:
            fold_name = steering_fold(fold)
            alpha = float(selection[f"{accent}/{fold_name}"]["selected_alpha"])
            adaptive = ge.read_jsonl(test_prediction_path(output, accent, fold, alpha))
            fixed = fixed_global_rows(global_output, accent, fold)
            references = baseline_test_rows(baseline, accent, fold)
            if len(adaptive) != len(references) or len(fixed) != len(references):
                raise RuntimeError(f"incomplete test condition for {accent}/{fold_name}")
            adaptive_h = {row["key"]: row["steered_hypothesis"] for row in adaptive}
            fixed_h = {row["key"]: row["steered_hypothesis"] for row in fixed}
            baseline_h = {row["key"]: baseline_by_key[row["key"]]["hypothesis"] for row in references}
            metrics = {
                "baseline": full_metrics(references, baseline_h),
                "global_alpha5": full_metrics(references, fixed_h),
                "adaptive_alpha": full_metrics(references, adaptive_h),
            }
            for system, hypotheses in (("baseline", baseline_h), ("global_alpha5", fixed_h), ("adaptive_alpha", adaptive_h)):
                combined[system].update(hypotheses)
            fold_rows.append(
                {
                    "accent": accent,
                    "fold": fold_name,
                    "test_speaker": references[0]["speaker_id"],
                    "selected_alpha": alpha,
                    **{f"{system}_{name}": value for system, values in metrics.items() for name, value in values.items()},
                }
            )

    reference_rows = baseline_test_rows(baseline, "arabic", 1)
    reference_rows = []
    for accent in ACCENTS:
        for fold in FOLDS:
            reference_rows.extend(baseline_test_rows(baseline, accent, fold))
    overall = {system: full_metrics(reference_rows, hypotheses) for system, hypotheses in combined.items()}
    accent_summary = []
    for accent in ACCENTS:
        rows = []
        for fold in FOLDS:
            rows.extend(baseline_test_rows(baseline, accent, fold))
        accent_summary.append(
            {
                "accent": accent,
                **{
                    f"{system}_{name}": value
                    for system, hypotheses in combined.items()
                    for name, value in full_metrics(rows, hypotheses).items()
                },
            }
        )

    fields = list(fold_rows[0])
    with (output / "adaptive_alpha_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(fold_rows)
    with (output / "per_accent_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(accent_summary[0]))
        writer.writeheader()
        writer.writerows(accent_summary)
    atomic_json(output / "summary.json", {"overall": overall, "per_accent": accent_summary, "per_fold": fold_rows})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--strict-splits", type=Path, default=DEFAULT_STRICT)
    parser.add_argument("--steering-splits", type=Path, default=ge.DEFAULT_SPLITS)
    parser.add_argument("--dataset", type=Path, default=ms.DEFAULT_DATASET)
    parser.add_argument("--global-output", type=Path, default=ms.DEFAULT_OUTPUT)
    parser.add_argument("--baseline", type=Path, default=ge.DEFAULT_BASELINE)
    parser.add_argument("--model", type=Path, default=ge.DEFAULT_MODEL)
    parser.add_argument("--alphas", default=",".join(map(str, DEFAULT_ALPHAS)))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    alphas = parse_alphas(args.alphas)
    strict = read_json(args.strict_splits)
    steering = read_json(args.steering_splits)
    dataset = read_json(args.dataset)
    baseline = ge.read_jsonl(args.baseline)
    evidence = prepare_vectors(args.output, strict, steering, dataset, args.global_output)
    selection, model, processor = run_development(
        args.output, strict, alphas, args.model, args.batch_size, args.bootstrap_samples
    )
    run_test(
        args.output, baseline, selection, model, processor, args.model, args.batch_size, args.bootstrap_samples
    )
    summarize(args.output, baseline, selection, args.global_output)
    manifest = {
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "model": str(args.model.resolve()),
        "strict_splits": str(args.strict_splits.resolve()),
        "steering_splits": str(args.steering_splits.resolve()),
        "baseline": str(args.baseline.resolve()),
        "global_output": str(args.global_output.resolve()),
        "layer": LAYER,
        "alphas": alphas,
        "selection_metric": "development_corpus_wer",
        "direction_normalization": "unit_l2_in_evaluator",
        "test_transcripts_used_for_selection": False,
        "test_phone_labels_used": False,
        "folds": evidence,
    }
    atomic_json(args.output / "run_manifest.json", manifest)
    summary = read_json(args.output / "summary.json")["overall"]
    for system, values in summary.items():
        print(f"{system}: WER={100*values['corpus_wer']:.3f}% CER={100*values['cer']:.3f}% exact={values['exact_matches']}")
    print(f"elapsed_seconds={manifest['elapsed_seconds']:.1f}")


if __name__ == "__main__":
    main()
