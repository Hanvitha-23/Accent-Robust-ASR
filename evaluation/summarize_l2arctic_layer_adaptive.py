#!/usr/bin/env python3
"""Summarize the alpha-5 layer sweep and cross-fold adaptive-alpha policy."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import evaluate_l2arctic_global_steering as ge

ACCENTS = ("arabic", "hindi", "spanish")
FOLDS = (1, 2, 3, 4)
ALPHAS = (0.5, 1.0, 2.0, 5.0)


def main():
    root = Path(__file__).resolve().parents[1] / "experiment_outcome/global_steering_l2arctic/balanced_pilot_l15_l19"
    selected = {}
    for accent in ACCENTS:
        for fold in FOLDS:
            path = root / "selections" / accent / f"leave_both_fold{fold}.json"
            selected[(accent, fold)] = json.loads(path.read_text())["rows"]

    def results(accent, fold, layer, alpha):
        path = ge.combo_path(root, accent, fold, layer, alpha)
        rows = ge.read_jsonl(path)
        if len(rows) != len(selected[(accent, fold)]):
            raise RuntimeError(f"incomplete {path}: {len(rows)}/{len(selected[(accent, fold)])}")
        return rows

    layer_rows = []
    for scope in (*ACCENTS, "overall"):
        accents = ACCENTS if scope == "overall" else (scope,)
        base = [x for a in accents for f in FOLDS for x in selected[(a, f)]]
        for layer in range(32):
            pred = [x for a in accents for f in FOLDS for x in results(a, f, layer, 5.0)]
            metric = ge.paired_summary(base, pred, 1234 + layer, 2000)
            layer_rows.append({"scope": scope, "layer": layer, "alpha": 5.0, **metric})
    with (root / "layer_alpha5_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(layer_rows[0]))
        writer.writeheader(); writer.writerows(layer_rows)

    decisions = []
    chosen_results = {}
    for accent in ACCENTS:
        for target_fold in FOLDS:
            validation_folds = [f for f in FOLDS if f != target_fold]
            validation_selected = [x for f in validation_folds for x in selected[(accent, f)]]
            candidates = []
            for alpha in ALPHAS:
                validation_results = [x for f in validation_folds for x in results(accent, f, 18, alpha)]
                metric = ge.paired_summary(validation_selected, validation_results, 0, 0)
                candidates.append((metric["steered_corpus_wer"], alpha, metric))
            _, chosen_alpha, validation_metric = min(candidates)
            target_selected = selected[(accent, target_fold)]
            target_results = results(accent, target_fold, 18, chosen_alpha)
            target_metric = ge.paired_summary(target_selected, target_results, 2025701053 + target_fold, 2000)
            chosen_results[(accent, target_fold)] = target_results
            decisions.append(
                {
                    "accent": accent,
                    "target_fold": f"leave_both_fold{target_fold}",
                    "validation_folds": ",".join(str(f) for f in validation_folds),
                    "chosen_alpha": chosen_alpha,
                    "validation_baseline_corpus_wer": validation_metric["baseline_corpus_wer"],
                    "validation_steered_corpus_wer": validation_metric["steered_corpus_wer"],
                    "target_baseline_corpus_wer": target_metric["baseline_corpus_wer"],
                    "target_steered_corpus_wer": target_metric["steered_corpus_wer"],
                    "target_delta_corpus_wer": target_metric["delta_corpus_wer"],
                    "target_improved": target_metric["improved"],
                    "target_degraded": target_metric["degraded"],
                    "target_unchanged": target_metric["unchanged"],
                }
            )
    with (root / "adaptive_alpha_crossfold.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(decisions[0]))
        writer.writeheader(); writer.writerows(decisions)

    adaptive = []
    for scope in (*ACCENTS, "overall"):
        accents = ACCENTS if scope == "overall" else (scope,)
        base = [x for a in accents for f in FOLDS for x in selected[(a, f)]]
        pred = [x for a in accents for f in FOLDS for x in chosen_results[(a, f)]]
        metric = ge.paired_summary(base, pred, 2025701053, 5000)
        adaptive.append({"scope": scope, "policy": "leave-one-fold-out accent-adaptive alpha", **metric})
    with (root / "adaptive_alpha_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(adaptive[0]))
        writer.writeheader(); writer.writerows(adaptive)

    lines = [
        "# Layer and Adaptive-Strength Analysis", "",
        "The layer sweep holds alpha fixed at 5 across all 32 encoder layers. Strength sensitivity uses the existing layer-18 alpha grid. The adaptive policy chooses one accent-specific alpha for each target fold using only the other three folds, then evaluates that frozen choice on the held-out fold.", "",
        "## Best alpha-5 layers on the balanced exploratory set", "",
        "| Scope | Best layer | Baseline corpus WER | Steered corpus WER | Delta pp |", "|---|---:|---:|---:|---:|",
    ]
    for scope in (*ACCENTS, "overall"):
        best = min((x for x in layer_rows if x["scope"] == scope), key=lambda x: x["steered_corpus_wer"])
        lines.append(
            f"| {scope.title()} | {best['layer']} | {100*best['baseline_corpus_wer']:.2f}% | "
            f"{100*best['steered_corpus_wer']:.2f}% | {100*best['delta_corpus_wer']:+.2f} |"
        )
    lines += ["", "These best-on-balanced-set layer values are exploratory and optimistically selected; the separately frozen full-test L18 result remains the main global-steering estimate.", "", "## Cross-fold adaptive alpha", "", "| Accent | Target fold | Chosen alpha | Target WER delta pp | Improved / degraded / same |", "|---|---|---:|---:|---:|"]
    for row in decisions:
        lines.append(
            f"| {row['accent'].title()} | {row['target_fold']} | {row['chosen_alpha']:g} | "
            f"{100*row['target_delta_corpus_wer']:+.2f} | {row['target_improved']} / {row['target_degraded']} / {row['target_unchanged']} |"
        )
    lines += ["", "| Scope | Baseline corpus WER | Adaptive corpus WER | Delta pp (95% CI) |", "|---|---:|---:|---:|"]
    for row in adaptive:
        ci = row["delta_corpus_wer_bootstrap_95_ci"]
        lines.append(
            f"| {row['scope'].title()} | {100*row['baseline_corpus_wer']:.2f}% | {100*row['steered_corpus_wer']:.2f}% | "
            f"{100*row['delta_corpus_wer']:+.2f} [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}] |"
        )
    lines += ["", "Complete layer and fold decisions are saved in `layer_alpha5_summary.csv`, `adaptive_alpha_crossfold.csv`, and `adaptive_alpha_summary.csv`.", ""]
    (root / "LAYER_ADAPTIVE_REPORT.md").write_text("\n".join(lines))
    print(root / "LAYER_ADAPTIVE_REPORT.md")


if __name__ == "__main__":
    main()
