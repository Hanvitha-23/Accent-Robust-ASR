#!/usr/bin/env python3
"""Build the evaluation-ready tables, plots, manifest, and final report."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "experiment_outcome/linguistic_steering_improvements"
ADAPT = ROOT / "adaptive_alpha"
ORACLE = ROOT / "oracle_class_aware/balanced_alpha5"
PORTABLE = REPO / "download/Accent_Activation_Steering_Analysis_2026-11-03/tables/extended_analysis"


def read_csv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    rows = list(rows)
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def f(row, key):
    return float(row[key])


def system_row(source, scope, system):
    return next(row for row in source if row["scope"] == scope and row["system"] == system)


def bootstrap_adaptive_vs_global(reps=5000, seed=1234):
    rows = [json.loads(line) for line in (ADAPT / "phonetic_analysis/per_utterance.jsonl").open()]
    adaptive = np.array([row["adaptive_word_errors"] for row in rows])
    global_errors = np.array([row["global_word_errors"] for row in rows])
    words = np.array([row["ref_words"] for row in rows])
    rng = np.random.default_rng(seed)
    values = np.empty(reps)
    for start in range(0, reps, 500):
        size = min(500, reps - start)
        indices = rng.integers(0, len(rows), (size, len(rows)))
        values[start : start + size] = 100 * (adaptive[indices] - global_errors[indices]).sum(1) / words[indices].sum(1)
    return np.quantile(values, (0.025, 0.975)).tolist()


def build_comparisons(full, lora, pilot):
    rows = []
    for label, source, system, trained in (
        ("Baseline", full, "baseline", False),
        ("Global L18 alpha=5", full, "global", False),
        ("Adaptive alpha", full, "adaptive", False),
        ("LoRA rank=16", lora, "lora", True),
    ):
        row = system_row(source, "overall", system)
        wer = f(row, "corpus_wer")
        if label == "Baseline":
            delta = wer - f(system_row(full, "overall", "global"), "corpus_wer")
        elif label == "LoRA rank=16":
            delta = wer - f(system_row(full, "overall", "global"), "corpus_wer")
        else:
            delta = wer - f(system_row(full, "overall", "global"), "corpus_wer")
        rows.append({"method": label, "subset": "frozen_full_test", "utterances": 3762,
                     "oracle_assisted": False, "model_weight_training": trained,
                     "wer_percent": wer, "delta_wer_vs_global_same_subset_pp": delta,
                     "per_percent": f(row, "per"), "cer_percent": f(row, "cer_no_spaces"),
                     "exact_matches": int(row["exact_matches"]), "status": "completed"})
    global_pilot = f(system_row(pilot, "overall", "global"), "corpus_wer")
    for label, system, oracle in (("Baseline", "baseline", False), ("Global L18 alpha=5", "global", False),
                                   ("Oracle class-aware L18 alpha=5", "oracle", True)):
        row = system_row(pilot, "overall", system)
        rows.append({"method": label, "subset": "balanced_pilot", "utterances": 600,
                     "oracle_assisted": oracle, "model_weight_training": False,
                     "wer_percent": f(row, "corpus_wer"),
                     "delta_wer_vs_global_same_subset_pp": f(row, "corpus_wer") - global_pilot,
                     "per_percent": f(row, "per"), "cer_percent": f(row, "cer_no_spaces"),
                     "exact_matches": int(row["exact_matches"]), "status": "completed_exploratory"})
    write_csv(ROOT / "final_comparison.csv", rows)
    return rows


def build_accent_table(full, lora, pilot):
    rows = []
    for accent in ("arabic", "hindi", "spanish"):
        for label, source, system in (("Baseline", full, "baseline"), ("Global L18 alpha=5", full, "global"),
                                      ("Adaptive alpha", full, "adaptive"), ("LoRA rank=16", lora, "lora")):
            row = system_row(source, accent, system)
            rows.append({"subset": "frozen_full_test", "accent": accent, "method": label,
                         "utterances": int(row["utterances"]), "wer_percent": f(row, "corpus_wer"),
                         "per_percent": f(row, "per"), "cer_percent": f(row, "cer_no_spaces"),
                         "exact_matches": int(row["exact_matches"])})
        for label, system in (("Baseline", "baseline"), ("Global L18 alpha=5", "global"),
                              ("Oracle class-aware L18 alpha=5", "oracle")):
            row = system_row(pilot, accent, system)
            rows.append({"subset": "balanced_pilot", "accent": accent, "method": label,
                         "utterances": int(row["utterances"]), "wer_percent": f(row, "corpus_wer"),
                         "per_percent": f(row, "per"), "cer_percent": f(row, "cer_no_spaces"),
                         "exact_matches": int(row["exact_matches"])})
    write_csv(ROOT / "per_accent_comparison.csv", rows)


def build_speaker_table():
    adaptive = json.loads((ADAPT / "summary.json").read_text())["per_fold"]
    old = read_csv(PORTABLE / "speaker_system_summary.csv")
    lora = {row["speaker_id"]: row for row in old if row["system"] == "lora"}
    rows = []
    for item in adaptive:
        speaker = item["test_speaker"]
        for method, prefix in (("Baseline", "baseline"), ("Global L18 alpha=5", "global_alpha5"),
                               ("Adaptive alpha", "adaptive_alpha")):
            rows.append({"subset": "frozen_full_test", "accent": item["accent"], "fold": item["fold"],
                         "speaker_id": speaker, "method": method, "selected_alpha": item["selected_alpha"] if prefix == "adaptive_alpha" else "",
                         "utterances": item[f"{prefix}_utterances"], "wer_percent": 100 * item[f"{prefix}_corpus_wer"],
                         "exact_matches": item[f"{prefix}_exact_matches"]})
        row = lora[speaker]
        rows.append({"subset": "frozen_full_test", "accent": item["accent"], "fold": item["fold"],
                     "speaker_id": speaker, "method": "LoRA rank=16", "selected_alpha": "",
                     "utterances": row["utterances"], "wer_percent": 100 * f(row, "wer"),
                     "exact_matches": row["exact_matches"]})
    write_csv(ROOT / "per_speaker_comparison.csv", rows)


def build_phone_table():
    rows = []
    full = read_csv(ADAPT / "phonetic_analysis/phone_error_rates.csv")
    pilot = read_csv(ORACLE / "analysis/phone_error_rates.csv")
    for subset, source, candidate in (("frozen_full_test", full, "adaptive"), ("balanced_pilot", pilot, "oracle")):
        lookup = {(row["accent"], row["system"], row["phone"]): row for row in source}
        for (accent, system, phone), row in sorted(lookup.items()):
            if system != candidate or (accent, "global", phone) not in lookup:
                continue
            base = lookup[(accent, "global", phone)]
            rows.append({"subset": subset, "accent": accent, "phone": phone,
                         "candidate": candidate, "reference": "global",
                         "reference_count": row["reference_count"],
                         "global_error_rate_percent": 100 * f(base, "error_rate"),
                         "candidate_error_rate_percent": 100 * f(row, "error_rate"),
                         "delta_candidate_minus_global_pp": 100 * (f(row, "error_rate") - f(base, "error_rate"))})
    write_csv(ROOT / "phone_improvements.csv", rows)


def build_vector_diagnostics():
    rows = []
    vector_root = ROOT / "oracle_class_aware/class_aware_vectors_l18"
    for info_path in sorted(vector_root.rglob("split_info.json")):
        info = json.loads(info_path.read_text())
        vectors = np.stack([np.load(info_path.parent / "class_shift_vectors" / f"{name}.npy") for name in info["classes"]])
        norms = np.linalg.norm(vectors, axis=1)
        unit = vectors / norms[:, None]
        cosines = (unit @ unit.T)[np.triu_indices(len(vectors), 1)]
        rows.append({"accent": info["accent"], "fold": info["fold"],
                     "mean_pairwise_cosine": cosines.mean(), "min_pairwise_cosine": cosines.min(),
                     "max_pairwise_cosine": cosines.max(), "minimum_vector_norm": norms.min(),
                     "maximum_vector_norm": norms.max(),
                     "minimum_paired_utterances": min(group["paired_utterances"] for group in info["groups"].values()),
                     "minimum_aligned_frames": min(min(group["accent_frames"], group["standard_frames"]) for group in info["groups"].values())})
    write_csv(ROOT / "oracle_class_aware/vector_diagnostics.csv", rows)
    return rows


def make_figures(comparison, full_phone, pilot_phone):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    full = [row for row in comparison if row["subset"] == "frozen_full_test"]
    pilot = [row for row in comparison if row["subset"] == "balanced_pilot"]
    for ax, rows, title in ((axes[0], full, "Frozen full test (n=3,762)"), (axes[1], pilot, "Balanced oracle pilot (n=600)")):
        labels = [row["method"].replace(" L18 alpha=5", "\nL18 a=5").replace(" class-aware", "\nclass-aware") for row in rows]
        values = [float(row["wer_percent"]) for row in rows]
        colors = ["#808080", "#4472C4", "#ED7D31", "#70AD47"][:len(rows)]
        bars = ax.bar(labels, values, color=colors)
        ax.set_title(title); ax.set_ylabel("Corpus WER (%)"); ax.set_ylim(0, max(values) * 1.22)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    fig.savefig(ROOT / "wer_comparison.png", dpi=180)
    plt.close(fig)

    requested = [("Hindi TH", "hindi", "TH"), ("Hindi F", "hindi", "F"),
                 ("Spanish CH", "spanish", "CH"), ("Spanish AW", "spanish", "AW")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True, sharey=True)
    for ax, source, systems, title in ((axes[0], full_phone, ("baseline", "global", "adaptive"), "Full test: adaptive alpha"),
                                       (axes[1], pilot_phone, ("baseline", "global", "oracle"), "Pilot: oracle class-aware")):
        lookup = {(r["accent"], r["system"], r["phone"]): 100 * f(r, "error_rate") for r in source}
        x = np.arange(len(requested)); width = 0.25
        for offset, system in enumerate(systems):
            vals = [lookup[(accent, system, phone)] for _, accent, phone in requested]
            ax.bar(x + (offset - 1) * width, vals, width, label=system)
        ax.set_xticks(x, [label for label, _, _ in requested]); ax.set_title(title)
        ax.set_ylabel("Reference-phone error rate (%)"); ax.legend()
    fig.savefig(ROOT / "key_phone_error_rates.png", dpi=180)
    plt.close(fig)


def main():
    full = read_csv(ADAPT / "phonetic_analysis/system_summary.csv")
    lora = read_csv(PORTABLE / "system_summary.csv")
    pilot = read_csv(ORACLE / "analysis/system_summary.csv")
    comparison = build_comparisons(full, lora, pilot)
    build_accent_table(full, lora, pilot)
    build_speaker_table()
    build_phone_table()
    diagnostics = build_vector_diagnostics()
    make_figures(comparison, read_csv(ADAPT / "phonetic_analysis/phone_error_rates.csv"),
                 read_csv(ORACLE / "analysis/phone_error_rates.csv"))
    adaptive_ci = bootstrap_adaptive_vs_global()
    oracle_pair = next(row for row in read_csv(ORACLE / "analysis/paired_comparisons.csv")
                       if row["scope"] == "overall" and row["candidate"] == "oracle" and row["reference"] == "global")
    selections = json.loads((ADAPT / "adaptive_alpha_selection.json").read_text())
    alpha_rows = [f"| {key} | {value['selected_alpha']:g} | {value['development_scores'][0]['utterances']} |"
                  for key, value in selections.items()]
    full_rows = [row for row in comparison if row["subset"] == "frozen_full_test"]
    pilot_rows = [row for row in comparison if row["subset"] == "balanced_pilot"]
    table = lambda rows: [f"| {r['method']} | {float(r['wer_percent']):.3f} | {float(r['delta_wer_vs_global_same_subset_pp']):+.3f} | {float(r['per_percent']):.3f} | {float(r['cer_percent']):.3f} | {r['exact_matches']} |" for r in rows]
    report = [
        "# Linguistically-Aware Activation Steering: Evaluation Results", "",
        f"Generated {datetime.now(timezone.utc).isoformat()}. All numbers below are measured; full-test and pilot results are deliberately separated.", "",
        "## Executive result", "",
        "No lightweight steering extension beat the frozen global L18 alpha=5 WER of 12.986% on all 3,762 utterances. Adaptive alpha reached 13.487% (+0.501 points versus global); its paired 95% bootstrap CI was "
        f"[{adaptive_ci[0]:+.3f}, {adaptive_ci[1]:+.3f}], so there is no evidence of a WER improvement. It nevertheless improved 10/12 speakers versus baseline (global: 7/12), reduced CER to 5.180% versus global's 6.203%, and restored 69 exact matches.", "",
        "The oracle class-aware pilot failed strongly: 19.348% WER versus 12.374% for global on the identical 600 recordings. The oracle-minus-global difference was "
        f"{float(oracle_pair['wer_delta_pp']):+.3f} points (95% CI [{float(oracle_pair['wer_delta_95ci_low']):+.3f}, {float(oracle_pair['wer_delta_95ci_high']):+.3f}]). Soft/hybrid steering was therefore stopped according to the preregistered rule.", "",
        "## A. Motivation", "",
        "A single broadcast mean-shift direction improves aggregate WER but is inconsistent across speakers and phones, increases CER, and reduces exact matches. Adaptive strength tests whether fold-specific development data can control over-steering. Class-aware steering tests whether localizing separate directions to broad articulatory classes can correct phone-specific regressions.", "",
        "## B. Methods implemented", "",
        "### Global steering (reference)", "",
        r"At encoder layer 18, $\tilde H_t=H_t+\alpha\hat d_{accent}$ with $\alpha=5$. It uses no test-time phone information and does not train model weights.", "",
        "### Adaptive global strength", "",
        r"For fold $f$, $\alpha_f=\arg\min_{\alpha\in\{0,.5,1,2,3,4,5,7.5\}}\mathrm{WER}_{dev,f}(\alpha)$, then $\tilde H_t=H_t+\alpha_f\hat d_f$. Development speakers and sentences are disjoint from the target test fold, and development sentences are removed before recomputing each vector. No model weights are trained.", "",
        "### Oracle articulatory-class steering", "",
        r"$\tilde H_t=H_t+5\hat d_{accent,c_t}$ for seven mutually exclusive classes: stops, fricatives, affricates, nasals, approximants/liquids, vowels, and silence/other. Ground-truth test alignments provide $c_t$, so this is oracle-assisted and not deployable. No model weights are trained.", "",
        "### Soft and hybrid steering", "",
        r"Planned soft steering was $\tilde H_t=H_t+\alpha\sum_c P(c\mid H_t)\hat d_c$ and the hybrid was $\tilde H_t=H_t+\alpha[(1-\lambda)\hat d_{global}+\lambda\sum_cP(c\mid H_t)\hat d_c]$. They were not run because the oracle upper-bound failed.", "",
        "## C. Quantitative comparison", "",
        "### Frozen full test (primary; n=3,762)", "",
        "| Method | WER | Delta vs global | PER | CER | Exact matches |", "|---|---:|---:|---:|---:|---:|", *table(full_rows), "",
        "### Frozen balanced pilot (exploratory oracle comparison; n=600)", "",
        "| Method | WER | Delta vs global | PER | CER | Exact matches |", "|---|---:|---:|---:|---:|---:|", *table(pilot_rows), "",
        "Do not compare a pilot number directly with a full-test number. Within each table, systems use identical recordings.", "",
        "## Adaptive-alpha selections", "",
        "| Fold | Selected alpha | Development utterances |", "|---|---:|---:|", *alpha_rows, "",
        "All 60 overlap checks (test-vs-development speaker/sentence, test-vs-vector speaker/sentence, and development-vs-vector sentence) are empty in `adaptive_alpha/split_evidence.json`.", "",
        "## D. Most important findings", "",
        "- Adaptive alpha did not improve aggregate WER over fixed alpha=5, but it increased speaker coverage: 10/12 speakers improved over baseline instead of 7/12.",
        "- Adaptive alpha reduced the global method's CER regression (5.180% versus 6.203%) and recovered exact matches (1,946 versus 1,877), while remaining worse than baseline on both.",
        "- It mitigated key phone regressions: Hindi TH error was 28.477% versus 32.119% global; Spanish CH was 5.652% versus 9.130%; Spanish AW was 11.154% versus 13.077%. It gave back much of global's Hindi F gain (7.692% versus 3.175%).",
        "- Oracle class-aware steering was worse on WER, PER, CER, exact matches, and key phones. Hindi TH rose to 51.923% error on the pilot. Arabic manually substituted-phone error rose to 28.713% versus 15.842% global.",
        f"- Class vectors were supported by at least {min(int(r['minimum_paired_utterances']) for r in diagnostics)} paired utterances per fold/class, but were only moderately distinct (mean within-fold pairwise cosine {np.mean([float(r['mean_pairwise_cosine']) for r in diagnostics]):.3f}). Broad class directions appear to retain a large shared accent component, while hard frame-local application removes useful global context and creates discontinuous perturbations.",
        "- LoRA remains strongest at 8.309% WER but requires gradient-based adaptation. The best defensible lightweight result remains the original global steering method.", "",
        "## Correctness and reproducibility checks", "",
        "- Alpha=0: 369 cached-overlap development outputs matched the baseline after the project's text normalization; the eight raw-string differences were punctuation only.",
        "- Leakage: every recorded adaptive split overlap set is empty; oracle vectors reuse the established strict fold pair IDs.",
        "- Hooks: both evaluators remove hooks in `finally` blocks.",
        "- Padding/resolution: class masks are mutually exclusive, unaligned padded frames are all zero, and runtime checks confirmed the mask covers the actual encoder time dimension.",
        "- Soft/hybrid test-phone leakage: not applicable because those deployable methods were stopped before execution. Hybrid lambda=0 was consequently not run.", "",
        "## E. Evaluation-ready material", "",
        "![WER comparison](wer_comparison.png)", "", "![Key phone error rates](key_phone_error_rates.png)", "",
        "Talking points:", "",
        "1. Fixed global steering is still the strongest training-free configuration: 12.986% WER, a 1.860-point gain over baseline.",
        "2. Leakage-free adaptive alpha improves robustness and output fidelity, but not aggregate WER; it is a trade-off, not a new state of the art.",
        "3. Oracle class-aware steering is a falsified hypothesis in its current form: even perfect class labels underperform global steering by 6.974 points on the matched pilot.",
        "4. The negative oracle result justified stopping soft/hybrid work and avoiding an unsupported improvement claim.",
        "5. The phone analysis explains both sides: adaptive strength fixes TH/CH/AW regressions but loses some F gains; broad class-local directions are too correlated and disruptive.", "",
        "## Artifact map", "",
        "- `final_comparison.csv`, `per_accent_comparison.csv`, `per_speaker_comparison.csv`, `phone_improvements.csv`: presentation-ready tables.",
        "- `adaptive_alpha/`: selections, leakage evidence, predictions, full-test metrics, and phonetic analysis.",
        "- `oracle_class_aware/`: 11,124-item cache, 84 vectors, class counts, pilot predictions, diagnostics, and paired analysis.",
        "- `soft_class_aware/NOT_RUN.md` and `hybrid_steering/NOT_RUN.md`: stopping-rule records.",
        "- `run_manifest.json`: model, hardware, durations, checks, and source paths.", "",
        "## Limitations", "",
        "PER is text-derived from canonical TextGrid phones and first-pronunciation CMUdict hypotheses, not an acoustic phone-recognition score. The oracle study is a balanced pilot and not a deployable or full-test result. A better future class-aware method would need validation-calibrated intervention magnitude, smoother/overlapping phonetic posteriors, and an explicit global residual before another held-out test run.",
    ]
    (ROOT / "RESULTS_FOR_EVALUATION.md").write_text("\n".join(report) + "\n")

    extraction = json.loads((ROOT / "oracle_class_aware/class_aware_extraction_run.json").read_text())
    adaptive_manifest = json.loads((ADAPT / "run_manifest.json").read_text())
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": adaptive_manifest["model"], "layer": 18,
        "hardware": {"count": 3, "model": "NVIDIA GeForce RTX 2080 Ti", "memory_mib_each": 11264,
                     "usage": "Qwen2-Audio-7B sharded across all three GPUs"},
        "software": extraction["software"],
        "experiments": {
            "adaptive_alpha": {"status": "completed_full_test", "utterances": 3762,
                               "elapsed_seconds": adaptive_manifest["elapsed_seconds"],
                               "grid": adaptive_manifest["alphas"], "selection_metric": adaptive_manifest["selection_metric"]},
            "oracle_class_aware": {"status": "completed_balanced_pilot", "utterances": 600,
                                   "extraction_paths": extraction["n_paths"],
                                   "extraction_elapsed_seconds": extraction["run_stats"]["elapsed_seconds"],
                                   "pilot_approx_elapsed_seconds": 181, "alpha": 5, "oracle_phone_alignment": True},
            "soft_class_aware": {"status": "not_run_oracle_stopping_rule"},
            "hybrid_steering": {"status": "not_run_oracle_stopping_rule"},
        },
        "correctness_checks": {
            "alpha_zero_normalized_overlap": {"rows": 369, "normalized_mismatches": 0, "raw_punctuation_only_differences": 8},
            "adaptive_overlap_checks": {"checks": 60, "nonempty": 0},
            "oracle_vectors": {"count": 84, "finite": True, "shape": [1280]},
            "oracle_class_masks_mutually_exclusive": True, "padding_unsteered": True,
            "forward_hooks_removed_in_finally": True,
            "hybrid_lambda_zero": "not_applicable_method_not_run",
        },
        "primary_outputs": ["final_comparison.csv", "per_accent_comparison.csv", "per_speaker_comparison.csv",
                            "phone_improvements.csv", "wer_comparison.png", "key_phone_error_rates.png",
                            "RESULTS_FOR_EVALUATION.md"],
    }
    (ROOT / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote final evaluation package to {ROOT}")


if __name__ == "__main__":
    main()
