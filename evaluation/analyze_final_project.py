#!/usr/bin/env python3
"""Run the full paired linguistic analysis for all completed final systems."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import analyze_l2arctic_phonetics as core


def add_jsonl(predictions, system, path):
    predictions.setdefault(system, {})
    for line in path.open():
        row = json.loads(line)
        predictions[system][row["audio_path"]] = row["steered_hypothesis"]


def load_final_predictions(repo, splits):
    predictions = core.load_predictions(repo, splits)
    predictions["global_l18"] = predictions["steering"]
    root = repo / "experiment_outcome/final_project/multilayer_global"
    selection = json.loads((root / "multilayer_selection.json").read_text())
    for accent in core.ACCENTS:
        for fold in range(1, 5):
            fold_name = f"leave_both_fold{fold}"
            config = selection[f"{accent}/{fold_name}"]["selected_configuration"]
            add_jsonl(predictions, "multilayer_foldwise",
                      root / "heldout_test/predictions" / accent / fold_name / f"{config}.jsonl")
    pooled_selection = root / "pooled_multilayer_selection.json"
    if pooled_selection.exists():
        config = json.loads(pooled_selection.read_text())["selected_configuration"]
        for accent in core.ACCENTS:
            for fold in range(1, 5):
                fold_name = f"leave_both_fold{fold}"
                add_jsonl(predictions, "multilayer_pooled",
                          root / "heldout_test_pooled/predictions" / accent / fold_name /
                          f"{config}.jsonl")
    accent_selection = root / "accent_pooled_multilayer_selection.json"
    if accent_selection.exists():
        selected = json.loads(accent_selection.read_text())["selected_by_accent"]
        for accent in core.ACCENTS:
            for fold in range(1, 5):
                fold_name = f"leave_both_fold{fold}"
                config = selected[accent]
                add_jsonl(predictions, "multilayer_accent_pooled",
                          root / "heldout_test_accent_pooled/predictions" / accent /
                          fold_name / f"{config}.jsonl")
    residual = repo / "experiment_outcome/final_project/confidence_residual"
    residual_selection = residual / "confidence_residual_selection.json"
    if residual_selection.exists():
        selection = json.loads(residual_selection.read_text())
        for accent in core.ACCENTS:
            for fold in range(1, 5):
                fold_name = f"leave_both_fold{fold}"
                config = selection[f"{accent}/{fold_name}"]["selected_configuration"]
                add_jsonl(predictions, "confidence_residual",
                          residual / "heldout_test/predictions" / accent / fold_name /
                          f"{config}.jsonl")
                strict_global_path = (residual / "heldout_test_strict_global/predictions" /
                                      accent / fold_name / "global_l18_a5.jsonl")
                if strict_global_path.exists():
                    add_jsonl(predictions, "strict_global_l18", strict_global_path)
    carts_root = repo / "experiment_outcome/carts_asr"
    carts_selection = carts_root / "frozen_selection_before_test.json"
    if carts_selection.exists():
        selected = json.loads(carts_selection.read_text())
        for accent in core.ACCENTS:
            config = selected[accent]["selected_configuration"]
            for fold in range(1, 5):
                fold_name = f"leave_both_fold{fold}"
                path = (carts_root / "heldout_test/predictions" / accent /
                        fold_name / f"{config}.jsonl")
                if path.exists():
                    add_jsonl(predictions, "carts_lora", path)
    lsa_root = repo / "experiment_outcome/finetune/l2arctic_layer_sensitivity_lora_heldout"
    lsa_frozen = lsa_root / "frozen_selection_before_test.json"
    if lsa_frozen.exists():
        selected = json.loads(lsa_frozen.read_text())["accents"]
        predictions["lsa_lora"] = {}
        predictions["lsa_lora_raw"] = {}
        for accent in core.ACCENTS:
            for fold in range(1, 5):
                fold_name = f"leave_both_fold{fold}"
                path = lsa_root / "predictions" / accent / fold_name / "lora_only.jsonl"
                if path.exists():
                    add_jsonl(predictions, "lsa_lora_raw", path)
                if selected[accent]["selected_system"] == "lsa_lora":
                    if path.exists():
                        add_jsonl(predictions, "lsa_lora", path)
                else:
                    split_key = f"{accent}/{fold_name}"
                    for sample in splits[split_key]["test"]:
                        predictions["lsa_lora"][sample["audio"]] = predictions["lora"][sample["audio"]]
    expected = {sample["audio"] for values in splits.values() for sample in values["test"]}
    for system, values in predictions.items():
        if set(values) != expected:
            raise RuntimeError(f"{system}: expected {len(expected)} predictions, got {len(values)}")
    return predictions


def bootstrap_delta(rows, metric, candidate, reference, reps, seed):
    rng = np.random.default_rng(seed); count = len(rows)
    denominator_key = "ref_words" if metric == "word" else "ref_phones"
    denominator = np.asarray([row[denominator_key] for row in rows], dtype=np.int32)
    difference = np.asarray([
        row[f"{candidate}_{metric}_errors"] - row[f"{reference}_{metric}_errors"]
        for row in rows
    ], dtype=np.int32)
    draws = np.empty(reps, dtype=np.float64)
    chunk_size = 200
    for start in range(0, reps, chunk_size):
        stop = min(start + chunk_size, reps)
        ids = rng.integers(0, count, size=(stop - start, count), dtype=np.int32)
        draws[start:stop] = 100 * difference[ids].sum(axis=1) / denominator[ids].sum(axis=1)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(); repo = args.repo.resolve()
    output = (args.output or repo / "experiment_outcome/final_project/analysis").resolve()
    splits = json.loads((repo / "finetune/data/l2arctic_strict_aligned_splits.json").read_text())["accents"]
    predictions = load_final_predictions(repo, splits)

    # Reuse the established phone, articulatory, manual-annotation, and report
    # pipeline after replacing only its prediction loader and system list.
    core.SYSTEMS = tuple(predictions)
    core.load_predictions = lambda _repo, _splits: predictions
    core.boot = lambda rows, metric, candidate, reps, seed: bootstrap_delta(
        rows, metric, candidate, "baseline", reps, seed)
    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0], "--repo", str(repo), "--output", str(output),
                    "--bootstrap", str(args.bootstrap), "--seed", str(args.seed)]
        core.main()
    finally:
        sys.argv = old_argv

    rows = [json.loads(line) for line in (output / "per_utterance.jsonl").open()]
    scopes = {accent: [row for row in rows if row["accent"] == accent]
              for accent in core.ACCENTS}
    scopes["overall"] = rows
    comparisons = []
    candidates = [name for name in core.SYSTEMS if name not in ("baseline", "global_l18", "steering")]
    references = ["baseline", "global_l18"]
    if "strict_global_l18" in core.SYSTEMS:
        references.append("strict_global_l18")
    if "lora" in core.SYSTEMS:
        references.append("lora")
    for scope, selected_rows in scopes.items():
        for reference in references:
            reference_summary = core.summarize(selected_rows, scope, reference)
            for candidate in candidates:
                if candidate == reference:
                    continue
                candidate_summary = core.summarize(selected_rows, scope, candidate)
                word_ci = bootstrap_delta(selected_rows, "word", candidate, reference,
                                          args.bootstrap, args.seed)
                phone_ci = bootstrap_delta(selected_rows, "phone", candidate, reference,
                                           args.bootstrap, args.seed + 1)
                comparisons.append({
                    "scope": scope, "reference": reference, "candidate": candidate,
                    "utterances": len(selected_rows),
                    "wer_delta_pp": candidate_summary["corpus_wer"] - reference_summary["corpus_wer"],
                    "wer_delta_95ci_low": word_ci[0], "wer_delta_95ci_high": word_ci[1],
                    "per_delta_pp": candidate_summary["per"] - reference_summary["per"],
                    "per_delta_95ci_low": phone_ci[0], "per_delta_95ci_high": phone_ci[1],
                    "improved_utterances": sum(row[f"{candidate}_word_errors"] < row[f"{reference}_word_errors"] for row in selected_rows),
                    "unchanged_utterances": sum(row[f"{candidate}_word_errors"] == row[f"{reference}_word_errors"] for row in selected_rows),
                    "degraded_utterances": sum(row[f"{candidate}_word_errors"] > row[f"{reference}_word_errors"] for row in selected_rows),
                })
    path = output / "final_paired_comparisons.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
        writer.writeheader(); writer.writerows(comparisons)
    summary = json.loads((output / "summary.json").read_text())
    summary["final_paired_comparisons"] = comparisons
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = ["", "## Final-system paired comparisons", "",
             "Negative deltas favor the candidate. Confidence intervals use paired utterance bootstrap.", "",
             "| Scope | Reference | Candidate | WER delta pp (95% CI) | PER delta pp (95% CI) |",
             "|---|---|---|---:|---:|"]
    for item in comparisons:
        lines.append(
            f"| {item['scope'].title()} | {item['reference']} | {item['candidate']} | "
            f"{item['wer_delta_pp']:+.3f} [{item['wer_delta_95ci_low']:+.3f}, "
            f"{item['wer_delta_95ci_high']:+.3f}] | {item['per_delta_pp']:+.3f} "
            f"[{item['per_delta_95ci_low']:+.3f}, {item['per_delta_95ci_high']:+.3f}] |")
    with (output / "REPORT.md").open("a") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"Final analysis complete: {output}")


if __name__ == "__main__":
    main()
