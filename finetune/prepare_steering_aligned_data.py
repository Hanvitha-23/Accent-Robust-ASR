#!/usr/bin/env python3
"""
Generate finetune splits strictly aligned with steering leaveout data.

For each accent/fold, extracts the unique accent-side utterances from the
steering mean_shift_pair_ids and splits them into train/val. Test set is
taken from steering test_items (the full pool; exact balanced subset comes
from results.json at eval time).

Supports both VCTK and L2-Arctic datasets.

Usage:
    python prepare_steering_aligned_data.py \
        --dataset ../../data/vctk_locate_dataset.json \
        --splits ../../experiment_outcome/leaveout_vctk/splits.json \
        --output data/vctk_strict_aligned_splits.json \
        --accents scottish,southafrican,canadian,northernirish,irish

    python prepare_steering_aligned_data.py \
        --dataset ../../data/l2arctic_locate_dataset.json \
        --splits ../../experiment_outcome/leaveout_l2arctic/splits.json \
        --output data/l2arctic_strict_aligned_splits.json \
        --accents arabic,hindi,spanish
"""

import argparse
import json
import random
from pathlib import Path


def build_pair_lookup(dataset: dict) -> dict:
    """Build pair_id -> accent utterance info from the locate dataset."""
    lookup = {}
    for sid, sdata in dataset["sentences"].items():
        for p in sdata["pairs"]:
            lookup[p["pair_id"]] = {
                "audio": p["accent"]["audio_path"],
                "text": sdata["text"],
                "speaker_id": p["accent"]["speaker_id"],
                "sentence_id": sid,
            }
    return lookup


def extract_unique_accent_utterances(pair_ids: list, pair_lookup: dict) -> list:
    """Extract deduplicated accent utterances from a list of pair_ids."""
    seen = set()
    utterances = []
    missing = 0
    for pid in pair_ids:
        info = pair_lookup.get(pid)
        if info is None:
            missing += 1
            continue
        key = (info["speaker_id"], info["sentence_id"])
        if key not in seen:
            seen.add(key)
            utterances.append(info)
    if missing > 0:
        print(f"    WARNING: {missing} pair_ids not found in dataset")
    return utterances


def find_leave_both_conditions(accent_splits: dict) -> list:
    """Find all leave_both conditions (with or without fold suffixes)."""
    conditions = []
    for name in sorted(accent_splits.keys()):
        if name.startswith("leave_both"):
            conditions.append(name)
    return conditions


def process_accent(accent: str, accent_splits: dict, pair_lookup: dict,
                   val_ratio: float, seed: int) -> dict:
    """Process one accent: find leave_both conditions and generate splits."""
    lb_conditions = find_leave_both_conditions(accent_splits)
    if not lb_conditions:
        print(f"  [skip] No leave_both conditions found for {accent}")
        return {}

    results = {}
    for condition in lb_conditions:
        # Key for multi-fold: "accent/condition", single: "accent"
        if len(lb_conditions) > 1:
            key = f"{accent}/{condition}"
        else:
            key = accent

        cond_data = accent_splits[condition]
        held_out = cond_data["held_out_speakers"]
        ms_pair_ids = cond_data["mean_shift_pair_ids"]
        test_items_raw = cond_data.get("test_items", [])

        print(f"\n  {key}")
        print(f"    held_out: {held_out}, ms_pairs: {len(ms_pair_ids)}")

        # Extract unique accent utterances from mean_shift pairs
        accent_utts = extract_unique_accent_utterances(ms_pair_ids, pair_lookup)
        speakers = sorted(set(u["speaker_id"] for u in accent_utts))
        sentences = sorted(set(u["sentence_id"] for u in accent_utts))

        # Verify no held-out speaker in training
        for u in accent_utts:
            assert u["speaker_id"] not in held_out, \
                f"Held-out speaker {u['speaker_id']} in mean_shift!"

        print(f"    unique utterances: {len(accent_utts)}, speakers: {len(speakers)}, sentences: {len(sentences)}")

        # Split train / val
        rng = random.Random(seed)
        shuffled = list(accent_utts)
        rng.shuffle(shuffled)
        n_val = max(1, int(len(shuffled) * val_ratio))
        val_samples = shuffled[:n_val]
        train_samples = shuffled[n_val:]

        # Test = steering test_items
        test_samples = [
            {"audio": it["audio_path"], "text": it["text"],
             "speaker_id": it.get("speaker_id", ""),
             "sentence_id": it.get("sentence_id", "")}
            for it in test_items_raw
        ]
        test_speakers = sorted(set(s["speaker_id"] for s in test_samples))

        print(f"    train: {len(train_samples)}, val: {n_val}, test: {len(test_samples)}")

        # Verify speaker disjoint
        train_val_speakers = set(s["speaker_id"] for s in train_samples + val_samples)
        test_speaker_set = set(s["speaker_id"] for s in test_samples)
        speaker_overlap = train_val_speakers & test_speaker_set
        assert len(speaker_overlap) == 0, \
            f"Speaker overlap in {key}: {speaker_overlap}"

        # Verify zero audio overlap
        train_val_audios = set(s["audio"] for s in train_samples + val_samples)
        test_audios = set(s["audio"] for s in test_samples)
        assert len(train_val_audios & test_audios) == 0, \
            f"Audio overlap in {key}!"

        print(f"    ✓ verified: speaker-disjoint, zero audio overlap")

        split_info = {
            "accent": accent,
            "dataset": "strict_aligned",
            "seed": seed,
            "steering_condition": condition,
            "held_out_speakers": held_out,
            "train_speakers": sorted(train_val_speakers),
            "test_speakers": test_speakers,
            "num_steering_pairs": len(ms_pair_ids),
            "num_unique_utterances": len(accent_utts),
            "num_unique_sentences": len(sentences),
            "num_train": len(train_samples),
            "num_val": len(val_samples),
            "num_test": len(test_samples),
        }

        results[key] = {
            "train": train_samples,
            "validation": val_samples,
            "test": test_samples,
            "split_info": split_info,
        }

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="locate_dataset.json path")
    parser.add_argument("--splits", required=True, help="steering splits.json path")
    parser.add_argument("--output", required=True, help="Output splits JSON")
    parser.add_argument("--accents", default=None, help="Comma-separated accents (default: all)")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    with open(args.dataset) as f:
        dataset = json.load(f)
    with open(args.splits) as f:
        steering_splits = json.load(f)

    pair_lookup = build_pair_lookup(dataset)
    print(f"Loaded {len(pair_lookup)} pairs from dataset")

    accents = args.accents.split(",") if args.accents else list(steering_splits.keys())

    all_results = {}
    for accent in accents:
        print(f"\n{'='*60}")
        print(f"Processing: {accent}")
        if accent not in steering_splits:
            print(f"  [skip] Not in splits.json")
            continue
        results = process_accent(
            accent, steering_splits[accent], pair_lookup,
            args.val_ratio, args.seed,
        )
        all_results.update(results)

    output = {"accents": all_results}
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Saved {len(all_results)} accent/fold entries to {args.output}")
    for key, data in sorted(all_results.items()):
        si = data["split_info"]
        print(f"  {key}: train={si['num_train']}, val={si['num_val']}, "
              f"test={si['num_test']}, speakers={len(si['train_speakers'])}→{len(si['test_speakers'])}")


if __name__ == "__main__":
    main()
