#!/usr/bin/env python3
"""Create ranked linguistic findings from the extended L2-ARCTIC CSVs."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, default=Path("experiment_outcome/extended_analysis_l2arctic"))
    parser.add_argument("--min-phone-count", type=int, default=100)
    args = parser.parse_args()
    root = args.analysis.resolve()

    phone = read(root / "phone_error_rates.csv")
    category = read(root / "articulatory_categories.csv")
    manual = read(root / "manual_pronunciation_events.csv")
    manual_asr = read(root / "manual_annotation_asr_accuracy.csv")

    phone_index = {(x["accent"], x["system"], x["phone"]): x for x in phone}
    phone_deltas = []
    for accent in ("arabic", "hindi", "spanish"):
        phones = sorted({x["phone"] for x in phone if x["accent"] == accent})
        for candidate in ("steering", "lora"):
            for phoneme in phones:
                baseline = phone_index.get((accent, "baseline", phoneme))
                adapted = phone_index.get((accent, candidate, phoneme))
                if not baseline or not adapted:
                    continue
                phone_deltas.append({
                    "accent": accent, "candidate": candidate, "phone": phoneme,
                    "reference_count": int(baseline["reference_count"]),
                    "baseline_error_rate": float(baseline["error_rate"]),
                    "candidate_error_rate": float(adapted["error_rate"]),
                    "delta_error_rate": float(adapted["error_rate"]) - float(baseline["error_rate"]),
                })
    write(root / "phone_error_deltas.csv", phone_deltas)

    category_index = {(x["accent"], x["system"], x["dimension"], x["category"]): x for x in category}
    category_deltas = []
    for accent in ("arabic", "hindi", "spanish"):
        groups = sorted({(x["dimension"], x["category"]) for x in category if x["accent"] == accent})
        for candidate in ("steering", "lora"):
            for dimension, group in groups:
                baseline = category_index[(accent, "baseline", dimension, group)]
                adapted = category_index[(accent, candidate, dimension, group)]
                category_deltas.append({
                    "accent": accent, "candidate": candidate, "dimension": dimension, "category": group,
                    "reference_count": int(baseline["reference_count"]),
                    "baseline_error_rate": float(baseline["error_rate"]),
                    "candidate_error_rate": float(adapted["error_rate"]),
                    "delta_error_rate": float(adapted["error_rate"]) - float(baseline["error_rate"]),
                })
    write(root / "articulatory_category_deltas.csv", category_deltas)

    simple_manual = [x for x in manual_asr if "|" not in x["manual_status"]]
    manual_index = {(x["accent"], x["system"], x["manual_status"]): x for x in simple_manual}
    manual_deltas = []
    for accent in ("arabic", "hindi", "spanish"):
        for status in ("correct", "substitution", "deletion"):
            baseline = manual_index.get((accent, "baseline", status))
            if not baseline:
                continue
            for candidate in ("steering", "lora"):
                adapted = manual_index[(accent, candidate, status)]
                manual_deltas.append({
                    "accent": accent, "candidate": candidate, "manual_status": status,
                    "reference_phones": int(baseline["reference_phones"]),
                    "baseline_asr_phone_error_rate": float(baseline["asr_phone_error_rate"]),
                    "candidate_asr_phone_error_rate": float(adapted["asr_phone_error_rate"]),
                    "delta_error_rate": float(adapted["asr_phone_error_rate"]) - float(baseline["asr_phone_error_rate"]),
                })
    write(root / "manual_annotation_asr_deltas.csv", manual_deltas)

    lines = [
        "# Linguistic Findings", "",
        "Negative deltas mean fewer ASR phone errors than the unadapted baseline. Phone findings below require at least "
        f"{args.min_phone_count} reference occurrences. PER is text-derived; manual pronunciation findings use human L2-ARCTIC annotations.", "",
    ]
    for accent in ("arabic", "hindi", "spanish"):
        lines += [f"## {accent.title()}", ""]
        for candidate in ("steering", "lora"):
            subset = [x for x in phone_deltas if x["accent"] == accent and x["candidate"] == candidate and x["reference_count"] >= args.min_phone_count]
            best = sorted(subset, key=lambda x: x["delta_error_rate"])[:5]
            worse = [x for x in sorted(subset, key=lambda x: x["delta_error_rate"], reverse=True) if x["delta_error_rate"] > 0][:5]
            lines += [f"### {candidate.title()}: phone changes", "", "| Largest reductions | Count | Baseline | Adapted | Delta pp |", "|---|---:|---:|---:|---:|"]
            for x in best:
                lines.append(f"| {x['phone']} | {x['reference_count']} | {100*x['baseline_error_rate']:.2f}% | {100*x['candidate_error_rate']:.2f}% | {100*x['delta_error_rate']:+.2f} |")
            lines += ["", "| Regressions | Count | Baseline | Adapted | Delta pp |", "|---|---:|---:|---:|---:|"]
            if worse:
                for x in worse:
                    lines.append(f"| {x['phone']} | {x['reference_count']} | {100*x['baseline_error_rate']:.2f}% | {100*x['candidate_error_rate']:.2f}% | {100*x['delta_error_rate']:+.2f} |")
            else:
                lines.append("| None among eligible phones | — | — | — | — |")
            lines.append("")

        substitutions = [
            x for x in manual
            if x["accent"] == accent and x["event_type"] == "substitution"
        ]
        same_phone = sum(
            int(x["count"]) for x in substitutions if x["canonical"] == x["perceived"]
        )
        top_paths = sorted(
            [x for x in substitutions if x["canonical"] != x["perceived"]],
            key=lambda x: int(x["count"]), reverse=True,
        )[:8]
        lines += [
            "### Human-annotated pronunciation substitutions", "",
            "The ranking excludes annotation-marked substitutions whose canonical and perceived labels collapse to the same stress-normalized ARPABET phone "
            f"({same_phone} events for this accent); those events remain in the status-stratified ASR analysis below.", "",
            "| Canonical → perceived | Count |", "|---|---:|",
        ]
        for x in top_paths:
            lines.append(f"| {x['canonical']} → {x['perceived']} | {x['count']} |")
        lines.append("")

        lines += ["### ASR accuracy by manual pronunciation status", "", "| Candidate | Status | Phones | Baseline error | Adapted error | Delta pp |", "|---|---|---:|---:|---:|---:|"]
        for x in manual_deltas:
            if x["accent"] == accent:
                lines.append(f"| {x['candidate']} | {x['manual_status']} | {x['reference_phones']} | {100*x['baseline_asr_phone_error_rate']:.2f}% | {100*x['candidate_asr_phone_error_rate']:.2f}% | {100*x['delta_error_rate']:+.2f} |")
        lines.append("")

    lines += ["## Articulatory tables", "", "Complete place, manner, voicing, vowel height, backness, and rounding deltas are saved in `articulatory_category_deltas.csv`. These categories are based on reference phones; inserted phones are excluded because they have no reference category.", ""]
    (root / "LINGUISTIC_FINDINGS.md").write_text("\n".join(lines))
    print(f"Wrote ranked linguistic findings to {root}")


if __name__ == "__main__":
    main()
