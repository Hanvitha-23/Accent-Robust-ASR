#!/usr/bin/env python3
"""Validate raw corpus layouts and paired JSON files without loading a model."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


L2_SPEAKERS = {
    "Arabic": ("ABA", "SKA", "YBAA", "ZHAA"),
    "Chinese": ("BWC", "LXC", "NCC", "TXHC"),
    "Hindi": ("ASI", "RRBI", "SVBI", "TNI"),
    "Korean": ("HJK", "HKK", "YDCK", "YKWK"),
    "Spanish": ("EBVS", "ERMS", "MBMPS", "NJS"),
    "Vietnamese": ("HQTV", "PNV", "THV", "TLV"),
}
CMU_SPEAKERS = (
    "cmu_us_bdl_arctic",
    "cmu_us_clb_arctic",
    "cmu_us_rms_arctic",
    "cmu_us_slt_arctic",
)


def count_files(root: Path, pattern: str) -> int:
    return sum(1 for _ in root.glob(pattern)) if root.exists() else 0


def validate_raw_l2(root: Path, cmu_root: Path, errors: list[str]) -> None:
    print("\nRaw L2-ARCTIC / CMU-ARCTIC")
    if not (root / "PROMPTS").is_file():
        errors.append(f"missing L2 PROMPTS: {root / 'PROMPTS'}")
    for accent, speakers in L2_SPEAKERS.items():
        wav_total = 0
        annotation_total = 0
        for speaker in speakers:
            speaker_root = root / speaker
            wavs = count_files(speaker_root / "wav", "*.wav")
            grids = count_files(speaker_root, "**/*.TextGrid")
            annotations = count_files(speaker_root / "annotation", "*.TextGrid")
            wav_total += wavs
            annotation_total += annotations
            if not wavs or not grids or not annotations:
                errors.append(
                    f"{speaker}: wav={wavs}, TextGrid={grids}, annotations={annotations}"
                )
        print(
            f"  {accent:12s} speakers={len(speakers)} wavs={wav_total} "
            f"manual_annotations={annotation_total}"
        )
    for speaker in CMU_SPEAKERS:
        wavs = count_files(cmu_root / speaker / "wav", "*.wav")
        print(f"  {speaker:24s} wavs={wavs}")
        if not wavs:
            errors.append(f"missing CMU WAVs: {speaker}")


def validate_raw_vctk(root: Path, errors: list[str]) -> None:
    print("\nRaw VCTK")
    for entry in ("speaker-info.txt", "txt", "wav48_silence_trimmed"):
        path = root / entry
        print(f"  {entry:24s} {'OK' if path.exists() else 'MISSING'} -> {path.resolve()}")
        if not path.exists():
            errors.append(f"missing VCTK entry: {path}")


def validate_json(path: Path, errors: list[str]) -> None:
    print(f"\nPaired JSON: {path}")
    if not path.is_file():
        errors.append(f"missing paired JSON: {path}")
        print("  MISSING")
        return

    with path.open(encoding="utf-8") as handle:
        dataset = json.load(handle)
    sentences = dataset.get("sentences", {})
    pair_count = 0
    accent_pairs: Counter[str] = Counter()
    accent_speakers: dict[str, set[str]] = defaultdict(set)
    standard_speakers: set[str] = set()
    missing_audio: list[str] = []
    mismatched_audio_ids: list[str] = []
    bad_ids: list[str] = []
    duplicate_ids: set[str] = set()
    seen_ids: set[str] = set()

    for sentence_key, sentence in sentences.items():
        if sentence.get("sentence_id") != sentence_key or not sentence.get("text", "").strip():
            bad_ids.append(sentence_key)
        for pair in sentence.get("pairs", []):
            pair_count += 1
            pair_id = pair.get("pair_id", "")
            if pair_id in seen_ids:
                duplicate_ids.add(pair_id)
            seen_ids.add(pair_id)
            if not pair_id.startswith(f"{sentence_key}_"):
                bad_ids.append(pair_id or sentence_key)
            for role in ("standard", "accent"):
                sample = pair.get(role, {})
                audio_path = Path(sample.get("audio_path", ""))
                if not audio_path.is_file():
                    missing_audio.append(str(audio_path))
                stem = audio_path.stem
                if not (
                    stem == sentence_key
                    or stem.endswith(f"_{sentence_key}_mic1")
                    or stem.endswith(f"_{sentence_key}_mic2")
                ):
                    mismatched_audio_ids.append(str(audio_path))
            standard_speakers.add(pair.get("standard", {}).get("speaker_id", ""))
            accent = pair.get("accent", {}).get("accent", "unknown")
            speaker = pair.get("accent", {}).get("speaker_id", "")
            accent_pairs[accent] += 1
            accent_speakers[accent].add(speaker)

    declared = dataset.get("metadata", {}).get("total_pairs")
    if declared != pair_count:
        errors.append(f"{path.name}: metadata total_pairs={declared}, actual={pair_count}")
    if not sentences or not pair_count:
        errors.append(f"{path.name}: zero sentences or pairs")
    if missing_audio:
        errors.append(f"{path.name}: {len(missing_audio)} missing audio references")
    if mismatched_audio_ids:
        errors.append(f"{path.name}: {len(mismatched_audio_ids)} audio/sentence ID mismatches")
    if bad_ids:
        errors.append(f"{path.name}: {len(bad_ids)} inconsistent sentence/pair IDs")
    if duplicate_ids:
        errors.append(f"{path.name}: {len(duplicate_ids)} duplicate pair IDs")

    print(
        f"  sentences={len(sentences)} pairs={pair_count} "
        f"standard_speakers={len(standard_speakers - {''})} missing_audio={len(missing_audio)} "
        f"id_mismatches={len(mismatched_audio_ids)}"
    )
    for accent in sorted(accent_pairs):
        print(
            f"  {accent:15s} speakers={len(accent_speakers[accent] - {''}):2d} "
            f"pairs={accent_pairs[accent]}"
        )


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=project_root)
    parser.add_argument("--allow-missing", action="store_true", help="report missing datasets but exit zero")
    args = parser.parse_args()
    root = args.project_root.resolve()
    errors: list[str] = []

    validate_raw_l2(root / "data/l2arctic", root / "data/cmu_arctic", errors)
    validate_raw_vctk(root / "data/vctk", errors)
    validate_json(root / "data/l2arctic_locate_dataset.json", errors)
    validate_json(root / "data/vctk_locate_dataset.json", errors)

    if errors:
        print("\nValidation issues:")
        for error in errors:
            print(f"  - {error}")
        return 0 if args.allow_missing else 1
    print("\nAll dataset checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
