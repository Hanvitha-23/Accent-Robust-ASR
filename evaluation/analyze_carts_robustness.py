#!/usr/bin/env python3
"""Paired robustness and routing analysis for frozen CARTS-LoRA predictions."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def summarize(rows, scope_type, scope):
    ref = sum(row["ref_words"] for row in rows)
    le = sum(row["lora_word_errors"] for row in rows)
    ce = sum(row["carts_lora_word_errors"] for row in rows)
    delta = [row["carts_lora_word_errors"] - row["lora_word_errors"] for row in rows]
    return {
        "scope_type": scope_type, "scope": scope, "utterances": len(rows),
        "reference_words": ref, "lora_word_errors": le, "carts_word_errors": ce,
        "lora_wer_percent": 100 * le / ref,
        "carts_wer_percent": 100 * ce / ref,
        "absolute_wer_delta_pp": 100 * (ce - le) / ref,
        "relative_error_reduction_percent": 100 * (le - ce) / le if le else 0.0,
        "lora_exact_matches": sum(row["lora_exact"] for row in rows),
        "carts_exact_matches": sum(row["carts_lora_exact"] for row in rows),
        "utterances_improved": sum(value < 0 for value in delta),
        "utterances_tied": sum(value == 0 for value in delta),
        "utterances_degraded": sum(value > 0 for value in delta),
        "large_improvements_ge2_errors": sum(value <= -2 for value in delta),
        "large_regressions_ge2_errors": sum(value >= 2 for value in delta),
        "mean_gate": float(np.mean([row["carts_mean_gate"] for row in rows])),
        "mean_ood_distance": float(np.mean([row["carts_mean_ood_distance"] for row in rows])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--carts", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(); repo = args.repo.resolve()
    analysis = (args.analysis or repo / "experiment_outcome/final_project/analysis").resolve()
    carts = (args.carts or repo / "experiment_outcome/carts_asr").resolve()
    output = (args.output or analysis / "carts_robustness").resolve(); output.mkdir(parents=True, exist_ok=True)

    utterances = jsonl(analysis / "per_utterance.jsonl")
    if not utterances or "carts_lora_word_errors" not in utterances[0]:
        raise RuntimeError("Run analyze_final_project.py after CARTS held-out evaluation first")

    routed = {}
    for path in sorted((carts / "heldout_test/predictions").glob("*/*/*.jsonl")):
        for row in jsonl(path):
            routed[(row["accent"], row["fold"], row["audio_path"])] = row
    if len(routed) != len(utterances):
        raise RuntimeError(f"Prediction coverage mismatch: {len(routed)} != {len(utterances)}")
    for row in utterances:
        route = routed[(row["accent"], row["fold"], row["audio_path"])]
        row["carts_mean_gate"] = route["carts_mean_gate"]
        row["carts_mean_ood_distance"] = route["carts_mean_ood_distance"]
        row["carts_configuration"] = route["configuration"]

    groups = [("overall", "overall", utterances)]
    for field in ("accent", "speaker_id", "carts_configuration"):
        grouped = defaultdict(list)
        for row in utterances: grouped[row[field]].append(row)
        groups.extend((field, key, rows) for key, rows in sorted(grouped.items()))
    summaries = [summarize(rows, kind, scope) for kind, scope, rows in groups]
    write_csv(output / "paired_robustness_by_scope.csv", summaries)

    bins = [(0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.000001)]
    gate_rows = []
    for accent in ("overall", "arabic", "hindi", "spanish"):
        selected = utterances if accent == "overall" else [r for r in utterances if r["accent"] == accent]
        for low, high in bins:
            members = [r for r in selected if low <= r["carts_mean_gate"] < high]
            if members:
                result = summarize(members, "gate_bin", f"[{low:.2f},{min(high,1):.2f}{']' if high > 1 else ')'}")
                result["accent"] = accent; gate_rows.append(result)
    write_csv(output / "gate_bin_analysis.csv", gate_rows)

    delta = np.array([r["carts_lora_word_errors"] - r["lora_word_errors"] for r in utterances], dtype=float)
    gate = np.array([r["carts_mean_gate"] for r in utterances], dtype=float)
    ood = np.array([r["carts_mean_ood_distance"] for r in utterances], dtype=float)
    active = gate > 0
    correlations = {
        "gate_error_delta_pearson_active": float(np.corrcoef(gate[active], delta[active])[0, 1]) if active.sum() > 1 else None,
        "ood_error_delta_pearson_active": float(np.corrcoef(ood[active], delta[active])[0, 1]) if active.sum() > 1 else None,
        "identity_fallback_utterances": int((gate < 0.1).sum()),
        "active_transport_utterances": int(active.sum()),
        "total_utterances": len(utterances),
    }
    (output / "routing_diagnostics.json").write_text(json.dumps(correlations, indent=2) + "\n")

    overall = summaries[0]
    speaker_rows = [r for r in summaries if r["scope_type"] == "speaker_id"]
    improved_speakers = sum(r["carts_word_errors"] < r["lora_word_errors"] for r in speaker_rows)
    tied_speakers = sum(r["carts_word_errors"] == r["lora_word_errors"] for r in speaker_rows)
    degraded_speakers = sum(r["carts_word_errors"] > r["lora_word_errors"] for r in speaker_rows)
    report = f"""# CARTS-LoRA robustness analysis

This report compares the frozen CARTS-LoRA system with the same strict all-layer LoRA backbone on identical held-out utterances. CARTS configuration selection used development WER only.

## Overall paired result

- LoRA WER: **{overall['lora_wer_percent']:.3f}%**
- CARTS-LoRA WER: **{overall['carts_wer_percent']:.3f}%**
- Absolute change: **{overall['absolute_wer_delta_pp']:+.3f} percentage points**
- Relative error reduction: **{overall['relative_error_reduction_percent']:.2f}%**
- Exact matches: **{overall['lora_exact_matches']} -> {overall['carts_exact_matches']}**
- Utterances improved / tied / degraded: **{overall['utterances_improved']} / {overall['utterances_tied']} / {overall['utterances_degraded']}**
- Speakers improved / tied / degraded: **{improved_speakers} / {tied_speakers} / {degraded_speakers}**
- Large improvements / regressions (at least two word errors): **{overall['large_improvements_ge2_errors']} / {overall['large_regressions_ge2_errors']}**

## Safety interpretation

The Hindi development split selected `lora_only`, making its deployed route an explicit identity fallback. Arabic and Spanish used learned residual transport selected before held-out scoring. Gate-bin results, per-accent and per-speaker paired outcomes are retained as CSV files in this directory; they are diagnostic analyses, not additional test-set tuning.
"""
    (output / "CARTS_ROBUSTNESS_REPORT.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
