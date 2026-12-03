#!/usr/bin/env python3
"""Plot the phone regressions highlighted in the proposal-era analysis."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--analysis", type=Path, default=root / "experiment_outcome/final_project/analysis")
    parser.add_argument("--figures", type=Path, default=root / "experiment_outcome/final_project/figures")
    args = parser.parse_args(); args.figures.mkdir(parents=True, exist_ok=True)
    with (args.analysis / "phone_error_rates.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    index = {(row["accent"], row["system"], row["phone"]): 100 * float(row["error_rate"])
             for row in rows}
    targets = (("hindi", "TH"), ("spanish", "CH"), ("spanish", "AW"))
    systems = ("baseline", "global_l18", "multilayer_accent_pooled")
    labels = ("Baseline", "Global L18", "Accent-pooled multi-layer")
    colors = ("#9d9da1", "#f58518", "#4c78a8")
    x = np.arange(len(targets)); width = 0.24
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for offset, (system, label, color) in enumerate(zip(systems, labels, colors)):
        values = [index[(accent, system, phone)] for accent, phone in targets]
        bars = ax.bar(x + (offset - 1) * width, values, width, label=label, color=color)
        ax.bar_label(bars, labels=[f"{value:.1f}" for value in values], padding=2, fontsize=8)
    ax.set_xticks(x, [f"{accent.title()} /{phone}/" for accent, phone in targets])
    ax.set_ylabel("Reference-phone error rate (%)")
    ax.set_title("Previously identified global-steering phone regressions")
    ax.legend(frameon=False); ax.grid(axis="y", alpha=0.22)
    fig.tight_layout(); fig.savefig(args.figures / "previous_phone_regressions.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(args.figures / "previous_phone_regressions.png")


if __name__ == "__main__":
    main()
