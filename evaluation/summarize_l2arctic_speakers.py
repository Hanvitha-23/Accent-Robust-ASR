#!/usr/bin/env python3
"""Summarize WER/PER and adaptation deltas by held-out L2 speaker."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


SYSTEMS = ("baseline", "steering", "lora")


def main():
    root = Path(__file__).resolve().parents[1] / "experiment_outcome/extended_analysis_l2arctic"
    groups = defaultdict(list)
    with (root / "per_utterance.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            groups[(row["accent"], row["fold"], row["speaker_id"])].append(row)

    summaries = []
    for (accent, fold, speaker), rows in sorted(groups.items()):
        ref_words = sum(x["ref_words"] for x in rows)
        ref_phones = sum(x["ref_phones"] for x in rows)
        for system in SYSTEMS:
            word_errors = sum(x[f"{system}_word_errors"] for x in rows)
            phone_errors = sum(x[f"{system}_phone_errors"] for x in rows)
            summaries.append(
                {
                    "accent": accent,
                    "fold": fold,
                    "speaker_id": speaker,
                    "system": system,
                    "utterances": len(rows),
                    "ref_words": ref_words,
                    "word_errors": word_errors,
                    "wer": word_errors / ref_words,
                    "ref_phones": ref_phones,
                    "phone_errors": phone_errors,
                    "per": phone_errors / ref_phones,
                    "phone_substitutions": sum(x[f"{system}_phone_substitutions"] for x in rows),
                    "phone_deletions": sum(x[f"{system}_phone_deletions"] for x in rows),
                    "phone_insertions": sum(x[f"{system}_phone_insertions"] for x in rows),
                    "exact_matches": sum(x[f"{system}_exact"] for x in rows),
                }
            )
    with (root / "speaker_system_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader(); writer.writerows(summaries)

    index = {(x["accent"], x["fold"], x["speaker_id"], x["system"]): x for x in summaries}
    deltas = []
    for accent, fold, speaker in sorted(groups):
        baseline = index[(accent, fold, speaker, "baseline")]
        for candidate in ("steering", "lora"):
            adapted = index[(accent, fold, speaker, candidate)]
            deltas.append(
                {
                    "accent": accent,
                    "fold": fold,
                    "speaker_id": speaker,
                    "candidate": candidate,
                    "utterances": baseline["utterances"],
                    "baseline_wer": baseline["wer"],
                    "candidate_wer": adapted["wer"],
                    "wer_delta": adapted["wer"] - baseline["wer"],
                    "baseline_per": baseline["per"],
                    "candidate_per": adapted["per"],
                    "per_delta": adapted["per"] - baseline["per"],
                    "exact_delta": adapted["exact_matches"] - baseline["exact_matches"],
                }
            )
    with (root / "speaker_deltas.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(deltas[0]))
        writer.writeheader(); writer.writerows(deltas)

    lines = [
        "# Speaker-Level Heterogeneity", "",
        "Negative WER/PER deltas are improvements over the same speaker's unadapted baseline.", "",
        "| Accent | Speaker | Candidate | Baseline WER | Adapted WER | Delta pp | PER delta pp | Exact delta |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in deltas:
        lines.append(
            f"| {row['accent'].title()} | {row['speaker_id']} | {row['candidate']} | "
            f"{100*row['baseline_wer']:.2f}% | {100*row['candidate_wer']:.2f}% | "
            f"{100*row['wer_delta']:+.2f} | {100*row['per_delta']:+.2f} | {row['exact_delta']:+d} |"
        )
    for candidate in ("steering", "lora"):
        subset = [x for x in deltas if x["candidate"] == candidate]
        improved = sum(x["wer_delta"] < 0 for x in subset)
        same = sum(x["wer_delta"] == 0 for x in subset)
        worse = sum(x["wer_delta"] > 0 for x in subset)
        lines += ["", f"{candidate.title()} improves / ties / worsens speaker-level corpus WER for **{improved} / {same} / {worse}** of 12 speakers."]
    lines += ["", "Full error counts and operation breakdowns are in `speaker_system_summary.csv`; paired deltas are in `speaker_deltas.csv`.", ""]
    (root / "SPEAKER_FINDINGS.md").write_text("\n".join(lines))
    print(root / "SPEAKER_FINDINGS.md")


if __name__ == "__main__":
    main()
