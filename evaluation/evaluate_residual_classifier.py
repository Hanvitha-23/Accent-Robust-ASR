#!/usr/bin/env python3
"""Evaluate residual-gate classifiers on excluded strict development audio."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss

from compute_l2arctic_class_shifts import CLASSES
from evaluate_l2arctic_adaptive_alpha import ACCENTS, FOLDS, DEFAULT_STRICT, strict_key, steering_fold


def softmax(values):
    values = values - values.max(axis=1, keepdims=True)
    exp = np.exp(values)
    return exp / exp.sum(axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--output", type=Path, default=root / "experiment_outcome/final_project/confidence_residual")
    parser.add_argument("--strict-splits", type=Path, default=DEFAULT_STRICT)
    parser.add_argument("--class-cache", type=Path, default=root / "experiment_outcome/linguistic_steering_improvements/oracle_class_aware/class_activation_cache_l18")
    args = parser.parse_args()
    strict = json.loads(args.strict_splits.read_text())
    manifest = json.loads((args.class_cache / "manifest.json").read_text())
    index = {str(Path(path).resolve()): position for position, path in enumerate(manifest["paths"])}
    means = np.lib.format.open_memmap(args.class_cache / "class_means.float32.npy", mode="r")
    counts = np.load(args.class_cache / "frame_counts.int32.npy")
    rows = []; confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    all_true = []; all_probs = []
    for accent in ACCENTS:
        for fold in FOLDS:
            fold_name = steering_fold(fold)
            artifact = np.load(args.output / "fold_artifacts" / accent / fold_name / "classifier_and_directions.npz")
            xs = []; ys = []
            for item in strict["accents"][strict_key(accent, fold)]["validation"]:
                position = index[str(Path(item["audio"]).resolve())]
                for group in range(len(CLASSES)):
                    if counts[position, group] > 0:
                        xs.append(np.asarray(means[position, group], dtype=np.float32)); ys.append(group)
            x = np.stack(xs); y = np.asarray(ys)
            logits = ((x - artifact["mean"]) / artifact["std"]) @ artifact["coefficient"].T + artifact["intercept"]
            probabilities = softmax(logits); predicted = probabilities.argmax(axis=1)
            for reference, hypothesis in zip(y, predicted): confusion[reference, hypothesis] += 1
            rows.append({
                "accent": accent, "fold": fold_name, "development_examples": len(y),
                "accuracy": accuracy_score(y, predicted),
                "balanced_accuracy": balanced_accuracy_score(y, predicted),
                "macro_f1": f1_score(y, predicted, average="macro"),
                "log_loss": log_loss(y, probabilities, labels=np.arange(len(CLASSES))),
            })
            all_true.append(y); all_probs.append(probabilities)
    y = np.concatenate(all_true); probabilities = np.concatenate(all_probs); predicted = probabilities.argmax(axis=1)
    overall = {
        "development_examples": int(len(y)), "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, average="macro"),
        "log_loss": log_loss(y, probabilities, labels=np.arange(len(CLASSES))),
        "evaluation_partition": "strict development audio excluded from classifier fitting",
        "unit": "one oracle-aligned class-pooled activation per utterance/class with nonzero support",
        "limitation": "This evaluates pooled class summaries; the inference gate is applied to contextual encoder frames.",
    }
    with (args.output / "classifier_development_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (args.output / "classifier_development_confusion.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["reference_class", *CLASSES])
        for name, values in zip(CLASSES, confusion): writer.writerow([name, *values.tolist()])
    (args.output / "classifier_development_summary.json").write_text(json.dumps({"overall": overall, "per_fold": rows}, indent=2))
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
