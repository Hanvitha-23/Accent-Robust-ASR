#!/usr/bin/env python3
"""Create per-speaker metrics from the finalized paired-analysis records."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "experiment_outcome/final_project/analysis",
    )
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.analysis / "per_utterance.jsonl").open()]
    systems = sorted(
        key.removesuffix("_word_errors")
        for key in rows[0]
        if key.endswith("_word_errors") and key != "word_errors"
    )
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["accent"], row["speaker_id"])].append(row)

    output = []
    for (accent, speaker), selected in sorted(grouped.items()):
        for system in systems:
            ref_words = sum(row["ref_words"] for row in selected)
            ref_chars = sum(row["ref_chars"] for row in selected)
            ref_phones = sum(row["ref_phones"] for row in selected)
            word_errors = sum(row[f"{system}_word_errors"] for row in selected)
            char_errors = sum(row[f"{system}_char_errors"] for row in selected)
            phone_errors = sum(row[f"{system}_phone_errors"] for row in selected)
            output.append(
                {
                    "accent": accent,
                    "speaker": speaker,
                    "system": system,
                    "utterances": len(selected),
                    "ref_words": ref_words,
                    "word_errors": word_errors,
                    "wer": 100 * word_errors / ref_words,
                    "cer_no_spaces": 100 * char_errors / ref_chars,
                    "per": 100 * phone_errors / ref_phones,
                    "exact_matches": sum(row[f"{system}_exact"] for row in selected),
                }
            )

    path = args.analysis / "per_speaker_metrics.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(path)


if __name__ == "__main__":
    main()
