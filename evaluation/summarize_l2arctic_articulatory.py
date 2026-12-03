#!/usr/bin/env python3
"""Write compact place/manner/voicing and vowel-category findings."""
from __future__ import annotations

import csv
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1] / "experiment_outcome/extended_analysis_l2arctic"
    with (root / "articulatory_category_deltas.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    dimensions = (
        "consonant_place", "consonant_manner", "consonant_voicing",
        "vowel_height", "vowel_backness", "vowel_rounding",
    )
    lines = [
        "# Articulatory-Category Findings", "",
        "Deltas are changes in reference-phone substitution/deletion rate relative to the unadapted model; negative is better. Insertions are excluded because they have no reference articulatory category.", "",
    ]
    for accent in ("arabic", "hindi", "spanish"):
        lines += [f"## {accent.title()}", ""]
        for candidate in ("steering", "lora"):
            lines += [f"### {candidate.title()}", "", "| Dimension | Largest reduction | Delta pp | Largest regression | Delta pp |", "|---|---|---:|---|---:|"]
            for dimension in dimensions:
                subset = [
                    x for x in rows
                    if x["accent"] == accent and x["candidate"] == candidate and x["dimension"] == dimension
                ]
                best = min(subset, key=lambda x: float(x["delta_error_rate"]))
                worst = max(subset, key=lambda x: float(x["delta_error_rate"]))
                worst_label = worst["category"] if float(worst["delta_error_rate"]) > 0 else "none"
                worst_value = f"{100*float(worst['delta_error_rate']):+.2f}" if worst_label != "none" else "—"
                lines.append(
                    f"| {dimension.replace('_', ' ')} | {best['category']} (n={best['reference_count']}) | "
                    f"{100*float(best['delta_error_rate']):+.2f} | {worst_label} | {worst_value} |"
                )
            lines.append("")
    lines += [
        "## Complete data", "",
        "Every category, count, baseline rate, adapted rate, and delta is retained in `articulatory_category_deltas.csv`.", "",
    ]
    (root / "ARTICULATORY_FINDINGS.md").write_text("\n".join(lines))
    print(root / "ARTICULATORY_FINDINGS.md")


if __name__ == "__main__":
    main()
