#!/usr/bin/env python3
"""
Generate leave-out split definitions for VCTK leaveout experiments.

Two strategies based on speaker count:
- "large" (Scottish, American): fixed held-out set, 1 run × 4 conditions
- "small" (SouthAfrican, Irish, Canadian, NorthernIrish): N-fold CV for
  leave_speaker/leave_both, 1 run for control/leave_sentence

Usage:
    python generate_splits_vctk.py \
        --dataset ../../data/vctk_locate_dataset.json \
        --vctk-root ../../data/vctk \
        --output ../../experiment_outcome/leaveout_vctk/splits.json
"""

import argparse
import json
import os
import random
from pathlib import Path


MEAN_SHIFT_PAIRS = 1000

# ── Speaker definitions ──
# Large groups: fixed held-out
ACCENT_SPEAKERS = {
    "Scottish": {
        "all": [
            "p234", "p237", "p241", "p246", "p247", "p249", "p252", "p255",
            "p260", "p262", "p263", "p264", "p265", "p271", "p272", "p275",
            "p281", "p284", "p285",
        ],
        "held_out": ["p234", "p241", "p249", "p275"],
    },
    "American": {
        "all": [
            "p294", "p297", "p299", "p300", "p301", "p305", "p306", "p308",
            "p310", "p311", "p318", "p329", "p330", "p333", "p334", "p339",
            "p341", "p345", "p360", "p361",
        ],
        "held_out": ["p294", "p308", "p334", "p361"],
    },
    # Small group: N-fold CV (too few speakers for fixed held-out)
    "SouthAfrican": {
        "all": ["p314", "p323", "p336", "p347"],
    },
    "Irish": {
        "all": ["p245", "p266", "p283", "p288", "p295", "p298", "p313", "p340", "p364"],
        "held_out": ["p283", "p340"],
    },
    "Canadian": {
        "all": ["p302", "p303", "p307", "p312", "p316", "p317", "p343", "p363"],
        "held_out": ["p316", "p317"],
    },
    "NorthernIrish": {
        "all": ["p238", "p261", "p292", "p293", "p304", "p351"],
        "held_out": ["p238", "p261"],
    },
}

# Map accent name → lowercase key used in splits.json
ACCENT_KEY_MAP = {
    "Scottish": "scottish",
    "SouthAfrican": "southafrican",
    "American": "american",
    "Irish": "irish",
    "Canadian": "canadian",
    "NorthernIrish": "northernirish",
}


def load_pairs(dataset: dict, accent_name: str) -> list:
    pairs = []
    for sid, sdata in dataset["sentences"].items():
        for p in sdata["pairs"]:
            if p.get("accent", {}).get("accent") == accent_name:
                pairs.append({**p, "sentence_id": sid, "text": sdata["text"]})
    return pairs


def get_dataset_sentences(pairs: list) -> set:
    return set(p["sentence_id"] for p in pairs)


def discover_raw_utterances(vctk_root: Path, speaker: str, dataset_sents: set):
    """Discover all raw VCTK utterances for a speaker, split into dataset/novel."""
    wav_dir = (vctk_root / "wav48_silence_trimmed" / speaker).resolve()
    txt_dir = (vctk_root / "txt" / speaker).resolve()
    novel_items = []
    dataset_items = []

    if not wav_dir.exists():
        return dataset_items, novel_items

    for f in sorted(os.listdir(wav_dir)):
        if not f.endswith("_mic1.flac"):
            continue
        parts = f.replace("_mic1.flac", "").split("_", 1)
        if len(parts) != 2:
            continue
        spk_id, sent_id = parts

        txt_file = txt_dir / f"{spk_id}_{sent_id}.txt"
        if not txt_file.exists():
            continue

        text = txt_file.read_text().strip()
        audio_path = str(wav_dir / f)

        item = {
            "audio_path": audio_path,
            "text": text,
            "speaker_id": speaker,
            "sentence_id": sent_id,
        }

        if sent_id in dataset_sents:
            dataset_items.append(item)
        else:
            novel_items.append(item)

    return dataset_items, novel_items


def generate_large_splits(accent_name, all_pairs, vctk_root, dataset_sents):
    """For accents with enough speakers for a fixed held-out set."""
    info = ACCENT_SPEAKERS[accent_name]
    all_speakers = info["all"]
    held_out_list = info["held_out"]
    held_out = set(held_out_list)

    train_pairs = [p for p in all_pairs if p["accent"]["speaker_id"] not in held_out]
    all_pair_ids = [p["pair_id"] for p in all_pairs]

    rng = random.Random(42)
    ms_all = rng.sample(all_pair_ids, min(MEAN_SHIFT_PAIRS, len(all_pair_ids)))
    ms_train = rng.sample(
        [p["pair_id"] for p in train_pairs],
        min(MEAN_SHIFT_PAIRS, len(train_pairs)),
    )

    control = {
        "condition": "control",
        "mean_shift_pair_ids": ms_all,
        "test_pair_ids": ms_all,
    }

    leave_sent_test = []
    for spk in all_speakers:
        _, novel = discover_raw_utterances(vctk_root, spk, dataset_sents)
        leave_sent_test.extend(novel)
    leave_sentence = {
        "condition": "leave_sentence",
        "mean_shift_pair_ids": ms_all,
        "test_items": leave_sent_test,
    }

    leave_spk_test = []
    for spk in held_out_list:
        ds_items, _ = discover_raw_utterances(vctk_root, spk, dataset_sents)
        leave_spk_test.extend(ds_items)
    leave_speaker = {
        "condition": "leave_speaker",
        "held_out_speakers": held_out_list,
        "mean_shift_pair_ids": ms_train,
        "test_items": leave_spk_test,
    }

    leave_both_test = []
    for spk in held_out_list:
        _, novel = discover_raw_utterances(vctk_root, spk, dataset_sents)
        leave_both_test.extend(novel)
    leave_both = {
        "condition": "leave_both",
        "held_out_speakers": held_out_list,
        "mean_shift_pair_ids": ms_train,
        "test_items": leave_both_test,
    }

    return {
        "control": control,
        "leave_sentence": leave_sentence,
        "leave_speaker": leave_speaker,
        "leave_both": leave_both,
    }


def generate_small_splits(accent_name, all_pairs, vctk_root, dataset_sents):
    """For accents with few speakers: N-fold CV for leave_speaker/leave_both."""
    all_speakers = ACCENT_SPEAKERS[accent_name]["all"]
    all_pair_ids = [p["pair_id"] for p in all_pairs]

    rng = random.Random(42)
    ms_all = rng.sample(all_pair_ids, min(MEAN_SHIFT_PAIRS, len(all_pair_ids)))

    control = {
        "condition": "control",
        "mean_shift_pair_ids": ms_all,
        "test_pair_ids": ms_all,
    }

    leave_sent_test = []
    for spk in all_speakers:
        _, novel = discover_raw_utterances(vctk_root, spk, dataset_sents)
        leave_sent_test.extend(novel)
    leave_sentence = {
        "condition": "leave_sentence",
        "mean_shift_pair_ids": ms_all,
        "test_items": leave_sent_test,
    }

    splits = {"control": control, "leave_sentence": leave_sentence}

    for fold_idx, held_spk in enumerate(all_speakers, 1):
        fold_train_pairs = [
            p for p in all_pairs if p["accent"]["speaker_id"] != held_spk
        ]
        fold_rng = random.Random(42 + fold_idx)
        fold_ms = fold_rng.sample(
            [p["pair_id"] for p in fold_train_pairs],
            min(MEAN_SHIFT_PAIRS, len(fold_train_pairs)),
        )

        ds_items, novel_items = discover_raw_utterances(
            vctk_root, held_spk, dataset_sents
        )
        splits[f"leave_speaker_fold{fold_idx}"] = {
            "condition": "leave_speaker",
            "held_out_speakers": [held_spk],
            "mean_shift_pair_ids": fold_ms,
            "test_items": ds_items,
        }
        splits[f"leave_both_fold{fold_idx}"] = {
            "condition": "leave_both",
            "held_out_speakers": [held_spk],
            "mean_shift_pair_ids": fold_ms,
            "test_items": novel_items,
        }

    return splits


def main():
    parser = argparse.ArgumentParser(description="Generate leave-out splits for all VCTK accents")
    parser.add_argument(
        "--dataset", required=True, help="Path to vctk_locate_dataset.json"
    )
    parser.add_argument("--vctk-root", required=True, help="Path to data/vctk/")
    parser.add_argument("--output", required=True, help="Output splits.json path")
    args = parser.parse_args()

    with open(args.dataset) as f:
        dataset = json.load(f)
    vctk_root = Path(args.vctk_root)

    all_splits = {}

    for accent_name, accent_key in ACCENT_KEY_MAP.items():
        pairs = load_pairs(dataset, accent_name)
        if not pairs:
            print(f"[skip] {accent_name}: no pairs found in dataset")
            continue

        ds_sents = get_dataset_sentences(pairs)
        speakers = sorted(set(p["accent"]["speaker_id"] for p in pairs))

        has_held_out = "held_out" in ACCENT_SPEAKERS.get(accent_name, {})
        gen_fn = generate_large_splits if has_held_out else generate_small_splits

        print(f"\n{'='*60}")
        print(f"{accent_key}: {len(pairs)} pairs, {len(speakers)} speakers, "
              f"{len(ds_sents)} dataset sentences  [{'large' if has_held_out else 'small/CV'}]")

        accent_splits = gen_fn(accent_name, pairs, vctk_root, ds_sents)
        all_splits[accent_key] = accent_splits

        for name, split in accent_splits.items():
            n_ms = len(split["mean_shift_pair_ids"])
            if "test_pair_ids" in split:
                n_test = len(split["test_pair_ids"])
                test_type = "pairs"
            else:
                n_test = len(split["test_items"])
                test_type = "items"
            held = split.get("held_out_speakers", [])
            print(f"  {name}: ms={n_ms}, test={n_test} ({test_type})"
                  + (f", held_out={held}" if held else ""))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_splits, f, indent=2)
    print(f"\nSaved splits to {output_path}")


if __name__ == "__main__":
    main()
