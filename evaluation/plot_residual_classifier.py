#!/usr/bin/env python3
"""Plot row-normalized strict-development phonetic classifier confusion."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--input", type=Path, default=root / "experiment_outcome/final_project/confidence_residual/classifier_development_confusion.csv")
    parser.add_argument("--output", type=Path, default=root / "experiment_outcome/final_project/figures/residual_classifier_confusion.png")
    args = parser.parse_args()
    with args.input.open() as handle:
        rows = list(csv.reader(handle))
    labels = rows[0][1:]; values = np.asarray([[int(value) for value in row[1:]] for row in rows[1:]], dtype=float)
    normalized = 100 * values / values.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.2, 6.5)); image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("Reference class")
    ax.set_title("Phonetic gate on excluded strict-development summaries")
    for row in range(len(labels)):
        for column in range(len(labels)):
            value = normalized[row, column]
            if value >= 0.1:
                ax.text(column, row, f"{value:.1f}", ha="center", va="center",
                        color="white" if value > 55 else "#222222", fontsize=8)
    fig.colorbar(image, ax=ax, label="Row-normalized percentage")
    fig.tight_layout(); args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, bbox_inches="tight"); plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
