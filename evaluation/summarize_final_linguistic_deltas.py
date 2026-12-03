#!/usr/bin/env python3
"""Save phone and articulatory error-rate deltas versus global steering."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, default=Path(__file__).resolve().parents[1] / "experiment_outcome/final_project/analysis")
    args = parser.parse_args(); candidate = "multilayer_accent_pooled"; reference = "global_l18"
    phones = read(args.analysis / "phone_error_rates.csv")
    phone_index = {(row["accent"], row["system"], row["phone"]): row for row in phones}
    phone_rows = []
    for row in phones:
        if row["system"] != candidate:
            continue
        base = phone_index[(row["accent"], reference, row["phone"])]
        phone_rows.append({
            "accent": row["accent"], "phone": row["phone"],
            "reference_count": row["reference_count"], "reference_system": reference,
            "candidate_system": candidate,
            "global_error_rate_percent": 100 * float(base["error_rate"]),
            "candidate_error_rate_percent": 100 * float(row["error_rate"]),
            "delta_percentage_points": 100 * (float(row["error_rate"]) - float(base["error_rate"])),
        })
    phone_rows.sort(key=lambda row: (row["accent"], row["delta_percentage_points"], row["phone"]))
    write(args.analysis / "phone_error_deltas_vs_global.csv", phone_rows)

    categories = read(args.analysis / "articulatory_categories.csv")
    category_index = {(row["accent"], row["system"], row["dimension"], row["category"]): row for row in categories}
    category_rows = []
    for row in categories:
        if row["system"] != candidate:
            continue
        base = category_index[(row["accent"], reference, row["dimension"], row["category"])]
        category_rows.append({
            "accent": row["accent"], "dimension": row["dimension"], "category": row["category"],
            "reference_count": row["reference_count"], "reference_system": reference,
            "candidate_system": candidate,
            "global_error_rate_percent": 100 * float(base["error_rate"]),
            "candidate_error_rate_percent": 100 * float(row["error_rate"]),
            "delta_percentage_points": 100 * (float(row["error_rate"]) - float(base["error_rate"])),
        })
    category_rows.sort(key=lambda row: (row["accent"], row["dimension"], row["delta_percentage_points"]))
    write(args.analysis / "articulatory_error_deltas_vs_global.csv", category_rows)

    # The trained hybrid is compared with its own LoRA backbone so the table
    # isolates the contribution of CARTS rather than fine-tuning itself.
    if any(row["system"] == "carts_lora" for row in phones):
        candidate, reference = "carts_lora", "lora"
        phone_rows = []
        for row in phones:
            if row["system"] != candidate:
                continue
            base = phone_index[(row["accent"], reference, row["phone"])]
            phone_rows.append({
                "accent": row["accent"], "phone": row["phone"],
                "reference_count": row["reference_count"], "reference_system": reference,
                "candidate_system": candidate,
                "lora_error_rate_percent": 100 * float(base["error_rate"]),
                "carts_error_rate_percent": 100 * float(row["error_rate"]),
                "delta_percentage_points": 100 * (float(row["error_rate"]) - float(base["error_rate"])),
            })
        phone_rows.sort(key=lambda row: (row["accent"], row["delta_percentage_points"], row["phone"]))
        write(args.analysis / "phone_error_deltas_carts_vs_lora.csv", phone_rows)

        category_rows = []
        for row in categories:
            if row["system"] != candidate:
                continue
            base = category_index[(row["accent"], reference, row["dimension"], row["category"])]
            category_rows.append({
                "accent": row["accent"], "dimension": row["dimension"], "category": row["category"],
                "reference_count": row["reference_count"], "reference_system": reference,
                "candidate_system": candidate,
                "lora_error_rate_percent": 100 * float(base["error_rate"]),
                "carts_error_rate_percent": 100 * float(row["error_rate"]),
                "delta_percentage_points": 100 * (float(row["error_rate"]) - float(base["error_rate"])),
            })
        category_rows.sort(key=lambda row: (row["accent"], row["dimension"], row["delta_percentage_points"]))
        write(args.analysis / "articulatory_error_deltas_carts_vs_lora.csv", category_rows)

    for candidate in ("lsa_lora", "lsa_lora_raw"):
        if not any(row["system"] == candidate for row in phones):
            continue
        reference = "lora"; phone_rows = []
        for row in phones:
            if row["system"] != candidate:
                continue
            base = phone_index[(row["accent"], reference, row["phone"])]
            phone_rows.append({
                "accent": row["accent"], "phone": row["phone"],
                "reference_count": row["reference_count"], "reference_system": reference,
                "candidate_system": candidate,
                "lora_error_rate_percent": 100 * float(base["error_rate"]),
                "candidate_error_rate_percent": 100 * float(row["error_rate"]),
                "delta_percentage_points": 100 * (float(row["error_rate"]) - float(base["error_rate"])),
            })
        phone_rows.sort(key=lambda row: (row["accent"], row["delta_percentage_points"], row["phone"]))
        write(args.analysis / f"phone_error_deltas_{candidate}_vs_lora.csv", phone_rows)

        category_rows = []
        for row in categories:
            if row["system"] != candidate:
                continue
            base = category_index[(row["accent"], reference, row["dimension"], row["category"])]
            category_rows.append({
                "accent": row["accent"], "dimension": row["dimension"], "category": row["category"],
                "reference_count": row["reference_count"], "reference_system": reference,
                "candidate_system": candidate,
                "lora_error_rate_percent": 100 * float(base["error_rate"]),
                "candidate_error_rate_percent": 100 * float(row["error_rate"]),
                "delta_percentage_points": 100 * (float(row["error_rate"]) - float(base["error_rate"])),
            })
        category_rows.sort(key=lambda row: (row["accent"], row["dimension"], row["delta_percentage_points"]))
        write(args.analysis / f"articulatory_error_deltas_{candidate}_vs_lora.csv", category_rows)
    print(f"Saved linguistic deltas to {args.analysis}")


if __name__ == "__main__":
    main()
