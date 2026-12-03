#!/usr/bin/env python3
"""Create publication-ready figures from saved final-project results."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml


def aggregate_development(path):
    selection = json.loads(path.read_text())
    totals = defaultdict(lambda: [0, 0])
    for fold in selection.values():
        for row in fold["development_scores"]:
            totals[row["configuration"]][0] += row["word_errors"]
            totals[row["configuration"]][1] += row["reference_words"]
    return {name: 100 * errors / words for name, (errors, words) in totals.items()}


def save(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=220, bbox_inches="tight"); plt.close(fig)


def layer_plot(project, figures):
    path = project / "all_layer_global/multilayer_selection.json"
    if not path.exists():
        return
    scores = aggregate_development(path)
    layers = np.arange(32)
    values = np.asarray([scores[f"global_l{layer:02d}_a5"] for layer in layers])
    # The all-layer runner intentionally stores only the steered hypothesis, so
    # its ``baseline_*`` placeholders are empty. Reuse the exact same 12 strict
    # development folds evaluated at alpha=0 by the adaptive-alpha run.
    baseline_root = project.parent / "linguistic_steering_improvements/adaptive_alpha/development/predictions"
    baseline_errors = baseline_words = 0
    for prediction_file in baseline_root.glob("*/leave_both_fold*/layer_18_alpha_0.jsonl"):
        for line in prediction_file.open():
            row = json.loads(line)
            words = int(row["reference_words"])
            baseline_errors += round(float(row["steered_wer"]) * words)
            baseline_words += words
    if baseline_words == 0:
        raise RuntimeError(f"No alpha-zero strict-development predictions found under {baseline_root}")
    baseline_wer = 100 * baseline_errors / baseline_words
    best = int(np.argmin(values)); colors = ["#4c78a8"] * 32
    colors[18] = "#f58518"; colors[best] = "#54a24b"
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.bar(layers + 1, values, color=colors, width=0.82)
    ax.axhline(values[18], color="#f58518", linestyle="--", linewidth=1,
               label=f"Original block 19: {values[18]:.2f}%")
    ax.axhline(baseline_wer, color="#555555", linestyle=":", linewidth=1.2,
               label=f"No-steering baseline: {baseline_wer:.2f}%")
    ax.set(xlabel="Audio-encoder block (one-based)", ylabel="Pooled strict-development WER (%)",
           title="All 32 audio-encoder blocks evaluated at α=5")
    ax.set_xticks(layers + 1); ax.tick_params(axis="x", labelsize=8)
    ax.annotate(f"Best: block {best+1}\n{values[best]:.2f}%",
                (best + 1, values[best]), xytext=(0, 18), textcoords="offset points",
                ha="center", arrowprops={"arrowstyle": "->", "color": "#333333"})
    ax.legend(frameon=False); ax.grid(axis="y", alpha=0.22)
    save(fig, figures / "all_32_layers_development_wer.png")
    with (figures / "all_32_layers_development_wer.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["zero_based_layer", "one_based_block", "development_wer_percent",
                                                        "no_steering_development_wer_percent", "selected"])
        writer.writeheader()
        for layer, value in zip(layers, values):
            writer.writerow({"zero_based_layer": int(layer), "one_based_block": int(layer + 1),
                             "development_wer_percent": float(value),
                             "no_steering_development_wer_percent": float(baseline_wer),
                             "selected": layer == best})


def multilayer_plot(project, figures):
    path = project / "multilayer_global/multilayer_selection.json"
    if not path.exists():
        return
    scores = aggregate_development(path); ordered = sorted(scores, key=scores.get)
    labels = [name.replace("multi_", "L").replace("global_", "").replace("_s", " / s=").replace("_a", " / α=").replace("_", ",") for name in ordered]
    values = [scores[name] for name in ordered]
    colors = ["#54a24b" if index == 0 else ("#f58518" if name == "global_l18_a5" else "#4c78a8")
              for index, name in enumerate(ordered)]
    fig, ax = plt.subplots(figsize=(10.5, 5.7))
    positions = np.arange(len(ordered)); ax.barh(positions, values, color=colors)
    ax.set_yticks(positions, labels); ax.invert_yaxis()
    ax.set(xlabel="Pooled strict-development WER (%)", title="Energy-normalized multi-layer steering ablation")
    for position, value in zip(positions, values):
        ax.text(value + 0.06, position, f"{value:.2f}", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.22); save(fig, figures / "multilayer_development_ablation.png")


def final_metric_plot(project, figures):
    path = project / "analysis/system_summary.csv"
    if not path.exists():
        return
    rows = [row for row in csv.DictReader(path.open()) if row["scope"] == "overall"]
    preferred = ["baseline", "global_l18", "multilayer_foldwise", "multilayer_pooled", "multilayer_accent_pooled", "confidence_residual", "lora", "carts_lora", "lsa_lora"]
    by_system = {row["system"]: row for row in rows}; systems = [name for name in preferred if name in by_system]
    labels = [name.replace("_", "\n") for name in systems]
    metrics = (("corpus_wer", "WER"), ("cer_no_spaces", "CER"), ("per", "PER"))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    palette = ["#9d9da1", "#f58518", "#4c78a8", "#72b7b2", "#b279a2", "#e45756", "#54a24b", "#2f4b7c", "#7a5195"]
    for ax, (key, title) in zip(axes, metrics):
        values = [float(by_system[name][key]) for name in systems]
        ax.bar(np.arange(len(systems)), values, color=palette[:len(systems)])
        ax.set_title(title); ax.set_ylabel("Error rate (%)"); ax.grid(axis="y", alpha=0.2)
        ax.set_xticks(np.arange(len(systems)), labels, rotation=35, ha="right", fontsize=8)
        for position, value in enumerate(values):
            ax.text(position, value + 0.15, f"{value:.2f}", ha="center", fontsize=8)
    save(fig, figures / "final_wer_cer_per_comparison.png")


def lsa_allocation_plot(project, figures):
    layer_csv = project / "figures/all_32_layers_development_wer.csv"
    config_path = Path(__file__).resolve().parents[1] / "finetune/config/l2arctic_layer_sensitivity_lora_2080ti.yaml"
    if not layer_csv.exists() or not config_path.exists():
        return
    rows = list(csv.DictReader(layer_csv.open()))
    blocks = np.asarray([int(row["one_based_block"]) for row in rows])
    wer = np.asarray([float(row["development_wer_percent"]) for row in rows])
    no_steering = float(rows[0]["no_steering_development_wer_percent"])
    ranks = np.zeros(32, dtype=int)
    config = yaml.safe_load(config_path.read_text())
    for group in config["lora"]["layer_groups"]:
        ranks[np.asarray(group["layers"], dtype=int)] = int(group["rank"])
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 7.2), sharex=True,
                                      gridspec_kw={"height_ratios": [2.0, 1.25]})
    top.bar(blocks, wer, color="#4c78a8", width=0.82)
    top.axhline(no_steering, color="#777777", linestyle="--", linewidth=1.2,
                label=f"No steering: {no_steering:.2f}%")
    top.scatter([18], [wer[17]], color="#e45756", marker="*", s=150, zorder=3,
                label=f"Best block 18: {wer[17]:.2f}%")
    top.set_ylabel("Development WER (%)"); top.set_title("Development layer sensitivity and parameter-matched LSA-LoRA rank allocation")
    top.grid(axis="y", alpha=0.2); top.legend(frameon=False, ncol=2)
    colors = ["#e45756" if 16 <= block <= 21 else "#72b7b2" for block in blocks]
    bottom.bar(blocks, ranks, color=colors, width=0.82)
    bottom.set(xlabel="Audio-encoder block (one-based)", ylabel="LoRA rank")
    bottom.set_xticks(blocks); bottom.tick_params(axis="x", labelsize=7)
    bottom.grid(axis="y", alpha=0.2)
    save(fig, figures / "lsa_layer_sensitivity_rank_allocation.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1] / "experiment_outcome/final_project")
    args = parser.parse_args(); figures = args.project / "figures"; figures.mkdir(parents=True, exist_ok=True)
    layer_plot(args.project, figures); multilayer_plot(args.project, figures)
    final_metric_plot(args.project, figures); lsa_allocation_plot(args.project, figures)
    print(f"Figures written to {figures}")


if __name__ == "__main__":
    main()
