#!/usr/bin/env python3
"""Summarize balanced-set performance and direction stability by pair count."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import evaluate_l2arctic_global_steering as ge

ACCENTS = ("arabic", "hindi", "spanish")
FOLDS = (1, 2, 3, 4)
SIZES = (25, 50, 100, 250, 500, 1000)


def main():
    root = Path(__file__).resolve().parents[1] / "experiment_outcome/global_steering_l2arctic/data_efficiency"
    with (root / "direction_stability.csv").open(newline="") as handle:
        stability = list(csv.DictReader(handle))
    rows = []
    for size in SIZES:
        evaluation = root / f"eval_n{size:04d}"
        selected = {
            (a, f): json.loads((evaluation / "selections" / a / f"leave_both_fold{f}.json").read_text())["rows"]
            for a in ACCENTS for f in FOLDS
        }
        for scope in (*ACCENTS, "overall"):
            accents = ACCENTS if scope == "overall" else (scope,)
            base = [x for a in accents for f in FOLDS for x in selected[(a, f)]]
            pred = [
                x for a in accents for f in FOLDS
                for x in ge.read_jsonl(ge.combo_path(evaluation, a, f, 18, 5.0))
            ]
            if len(base) != len(pred):
                raise RuntimeError(f"incomplete n={size} {scope}: {len(pred)}/{len(base)}")
            metric = ge.paired_summary(base, pred, 2025701053 + size, 5000)
            cosines = [
                float(x["cosine_to_n1000"]) for x in stability
                if int(x["pairs"]) == size and int(x["layer"]) == 18
                and (scope == "overall" or x["accent"] == scope)
            ]
            rows.append(
                {
                    "scope": scope, "pairs": size,
                    "mean_l18_cosine_to_n1000": float(np.mean(cosines)),
                    "min_l18_cosine_to_n1000": float(np.min(cosines)),
                    **metric,
                }
            )
    with (root / "data_efficiency_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    lines = [
        "# Steering-Vector Data Efficiency", "",
        "Nested, deterministically shuffled prefixes of 25–1,000 paired utterances were used to estimate layer-18 directions. Every size is evaluated on the same frozen 600-utterance balanced set at alpha=5. Cosine similarity compares each direction with its fold's 1,000-pair direction.", "",
        "## Overall", "",
        "| Pairs/fold | Mean cosine to n=1000 | Min cosine | Baseline WER | Steered WER | Delta pp (95% CI) |", "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in [x for x in rows if x["scope"] == "overall"]:
        ci = row["delta_corpus_wer_bootstrap_95_ci"]
        lines.append(
            f"| {row['pairs']} | {row['mean_l18_cosine_to_n1000']:.4f} | {row['min_l18_cosine_to_n1000']:.4f} | "
            f"{100*row['baseline_corpus_wer']:.2f}% | {100*row['steered_corpus_wer']:.2f}% | "
            f"{100*row['delta_corpus_wer']:+.2f} [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}] |"
        )
    lines += ["", "## Accent-wise corpus WER delta (pp)", "", "| Pairs/fold | Arabic | Hindi | Spanish |", "|---:|---:|---:|---:|"]
    for size in SIZES:
        values = {x["scope"]: 100*x["delta_corpus_wer"] for x in rows if x["pairs"] == size}
        lines.append(f"| {size} | {values['arabic']:+.2f} | {values['hindi']:+.2f} | {values['spanish']:+.2f} |")
    lines += ["", "Complete metrics are saved in `data_efficiency_summary.csv`; exact nested pair permutations are in `subset_manifest.json`; per-fold/layer direction stability is in `direction_stability.csv`.", ""]
    (root / "DATA_EFFICIENCY_REPORT.md").write_text("\n".join(lines))
    print(root / "DATA_EFFICIENCY_REPORT.md")


if __name__ == "__main__":
    main()
