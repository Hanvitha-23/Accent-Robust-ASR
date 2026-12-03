#!/usr/bin/env python3
"""Make the checked-in strict L2-ARCTIC split file portable."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    payload = json.loads(args.input.read_text())
    missing = []
    changed = 0
    for split in payload["accents"].values():
        for partition in ("train", "validation", "test"):
            for row in split[partition]:
                path = args.dataset_root / row["speaker_id"] / "wav" / f'{row["sentence_id"]}.wav'
                row["audio"] = str(path.resolve())
                changed += 1
                if args.verify and not path.is_file():
                    missing.append(str(path))
    if missing:
        raise SystemExit(f"Missing {len(missing)} files; first missing path: {missing[0]}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {args.output} with {changed} remapped records; missing={len(missing)}")


if __name__ == "__main__":
    main()

