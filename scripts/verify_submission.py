#!/usr/bin/env python3
"""Validate required course-submission files, links, and large-file exclusions."""
from __future__ import annotations

import argparse
from pathlib import Path


REQUIRED = [
    "README.md", "requirements.txt", "LICENSE", "MODEL_CHECKPOINTS.md", "TEST_SET.md",
    "finetune/train.py", "finetune/evaluate.py", "finetune/lora_utils.py",
    "finetune/scripts/run_l2arctic_lsa_lora_2080ti.sh",
    "evaluation/select_lsa_lora.py", "evaluation/analyze_final_project.py",
    "results/tables/system_summary.csv", "results/tables/final_paired_comparisons.csv",
    "results/figures/all_32_layers_development_wer.png",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--allow-placeholders", action="store_true")
    args = parser.parse_args()
    missing = [name for name in REQUIRED if not (args.root / name).is_file()]
    large = [(p, p.stat().st_size) for p in args.root.rglob("*") if p.is_file() and p.stat().st_size >= 95_000_000]
    placeholders = []
    for path in args.root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".md", ".txt", ".cff"}:
            if "PUBLIC_" in path.read_text(errors="ignore"):
                placeholders.append(path)
    if missing:
        raise SystemExit("Missing required files:\n" + "\n".join(map(str, missing)))
    if large:
        raise SystemExit("GitHub-inappropriate large files:\n" + "\n".join(f"{p} {s}" for p, s in large))
    if placeholders and not args.allow_placeholders:
        raise SystemExit("Replace public URL placeholders:\n" + "\n".join(map(str, placeholders)))
    print(f"PASS: {len(REQUIRED)} required files; no files >=95 MB; placeholders={len(placeholders)}")


if __name__ == "__main__":
    main()

