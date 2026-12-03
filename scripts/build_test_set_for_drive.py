#!/usr/bin/env python3
"""Export the exact 3,762-utterance strict test union for course submission."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.splits.read_text())
    rows = {}
    for fold_key, split in payload["accents"].items():
        accent = fold_key.split("/", 1)[0]
        for item in split["test"]:
            key = (accent, item["speaker_id"], item["sentence_id"])
            rows[key] = item
    if len(rows) != 3762:
        raise SystemExit(f"Expected 3,762 unique tests, found {len(rows)}")
    audio_root = args.output / "audio"
    audio_root.mkdir(parents=True, exist_ok=True)
    metadata = []
    checksums = []
    for (accent, speaker, sentence), item in sorted(rows.items()):
        source = args.dataset_root / speaker / "wav" / f"{sentence}.wav"
        if not source.is_file():
            raise SystemExit(f"Missing {source}")
        relative = Path("audio") / accent / speaker / source.name
        target = args.output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source, target)
        metadata.append((accent, speaker, sentence, str(relative), item["text"]))
        checksums.append((digest(target), str(relative)))
    with (args.output / "metadata.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["accent", "speaker", "sentence_id", "audio", "reference"])
        writer.writerows(metadata)
    (args.output / "SHA256SUMS.txt").write_text("".join(f"{h}  {p}\n" for h, p in checksums))
    (args.output / "README.txt").write_text(
        "Exact L2-ARCTIC strict test union used in the project: 3,762 utterances, "
        "12 held-out speakers, 33,120 reference words. Preserve L2-ARCTIC attribution "
        "and redistribution terms.\n"
    )
    print(f"Exported {len(metadata)} utterances to {args.output}")


if __name__ == "__main__":
    main()

