#!/usr/bin/env python3
"""
Generate leave-out split definitions for L2-ARCTIC leaveout experiments.

Produces splits.json with:
- 6 accents (Arabic, Chinese, Hindi, Korean, Spanish, Vietnamese)
- Each accent: control, leave_sentence (1 run) + 4-fold CV for leave_speaker/leave_both

Key difference from VCTK: L2-ARCTIC's dataset JSON contains ALL sentences (947).
"Novel sentences" = dataset sentences NOT covered by the mean shift pairs (~300+).
Test items are built directly from the dataset (audio paths known), no raw dir scanning needed.

Usage:
    python generate_splits_l2arctic.py \
        --dataset ../../data/l2arctic_locate_dataset.json \
        --output ../../experiment_outcome/leaveout_l2arctic/splits.json
"""

import argparse
import json
import random
from pathlib import Path


MEAN_SHIFT_PAIRS = 1000

ACCENT_SPEAKERS = {
    "arabic":     ["ABA", "SKA", "YBAA", "ZHAA"],
    "chinese":    ["BWC", "LXC", "NCC", "TXHC"],
    "hindi":      ["ASI", "RRBI", "SVBI", "TNI"],
    "korean":     ["HJK", "HKK", "YDCK", "YKWK"],
    "spanish":    ["EBVS", "ERMS", "MBMPS", "NJS"],
    "vietnamese": ["HQTV", "PNV", "THV", "TLV"],
}

ACCENT_KEY_TO_NAME = {
    "arabic": "Arabic", "chinese": "Chinese", "hindi": "Hindi",
    "korean": "Korean", "spanish": "Spanish", "vietnamese": "Vietnamese",
}


def load_pairs(dataset: dict, accent_name: str) -> list:
    pairs = []
    for sid, sdata in dataset["sentences"].items():
        for p in sdata["pairs"]:
            if p.get("accent", {}).get("accent") == accent_name:
                pairs.append({**p, "sentence_id": sid, "text": sdata["text"]})
    return pairs


def get_sentences_from_pair_ids(pair_ids: list, pid_to_sent: dict) -> set:
    """Get unique sentence IDs covered by a list of pair IDs."""
    return set(pid_to_sent[pid] for pid in pair_ids if pid in pid_to_sent)


def build_test_items(dataset: dict, speakers: list, sentence_ids: set,
                     speaker_audio_map: dict) -> list:
    """Build test items for given speakers on given sentences."""
    items = []
    for sid in sorted(sentence_ids):
        text = dataset["sentences"][sid]["text"]
        for spk in speakers:
            audio_path = speaker_audio_map.get((spk, sid))
            if audio_path:
                items.append({
                    "audio_path": audio_path,
                    "text": text,
                    "speaker_id": spk,
                    "sentence_id": sid,
                })
    return items


def build_speaker_audio_map(pairs: list) -> dict:
    """Map (speaker_id, sentence_id) -> audio_path from pair data."""
    audio_map = {}
    for p in pairs:
        key = (p["accent"]["speaker_id"], p["sentence_id"])
        if key not in audio_map:
            audio_map[key] = p["accent"]["audio_path"]
    return audio_map


def generate_accent_splits(accent_key: str, all_pairs: list, speakers: list,
                           dataset: dict):
    """Generate splits for one accent. All accents use 4-fold CV."""
    all_pair_ids = [p["pair_id"] for p in all_pairs]
    pid_to_sent = {p["pair_id"]: p["sentence_id"] for p in all_pairs}
    all_sents = set(dataset["sentences"].keys())
    audio_map = build_speaker_audio_map(all_pairs)

    rng = random.Random(42)
    ms_all = rng.sample(all_pair_ids, min(MEAN_SHIFT_PAIRS, len(all_pair_ids)))
    ms_all_sents = get_sentences_from_pair_ids(ms_all, pid_to_sent)

    # Control: mean shift from all, test from the same pairs
    control = {
        "condition": "control",
        "mean_shift_pair_ids": ms_all,
        "test_pair_ids": ms_all,
    }

    # Leave Sentence: mean shift from all pairs, test = all speakers on non-ms sentences
    leave_sent_sents = all_sents - ms_all_sents
    leave_sent_test = build_test_items(dataset, speakers, leave_sent_sents, audio_map)
    leave_sentence = {
        "condition": "leave_sentence",
        "mean_shift_pair_ids": ms_all,
        "test_items": leave_sent_test,
    }

    splits = {
        "control": control,
        "leave_sentence": leave_sentence,
    }

    # 4-fold CV for leave_speaker and leave_both (hold out 1 speaker per fold)
    for fold_idx, held_spk in enumerate(speakers, 1):
        fold_train_pairs = [
            p for p in all_pairs if p["accent"]["speaker_id"] != held_spk
        ]
        fold_rng = random.Random(42 + fold_idx)
        fold_ms = fold_rng.sample(
            [p["pair_id"] for p in fold_train_pairs],
            min(MEAN_SHIFT_PAIRS, len(fold_train_pairs)),
        )
        fold_ms_sents = get_sentences_from_pair_ids(fold_ms, pid_to_sent)

        # Leave Speaker: held-out speaker on ALL dataset sentences
        leave_spk_test = build_test_items(
            dataset, [held_spk], all_sents, audio_map
        )

        # Leave Both: held-out speaker on sentences NOT in fold's mean shift
        leave_both_sents = all_sents - fold_ms_sents
        leave_both_test = build_test_items(
            dataset, [held_spk], leave_both_sents, audio_map
        )

        splits[f"leave_speaker_fold{fold_idx}"] = {
            "condition": "leave_speaker",
            "held_out_speakers": [held_spk],
            "mean_shift_pair_ids": fold_ms,
            "test_items": leave_spk_test,
        }

        splits[f"leave_both_fold{fold_idx}"] = {
            "condition": "leave_both",
            "held_out_speakers": [held_spk],
            "mean_shift_pair_ids": fold_ms,
            "test_items": leave_both_test,
        }

    return splits


def main():
    parser = argparse.ArgumentParser(description="Generate leave-out splits for L2-ARCTIC")
    parser.add_argument(
        "--dataset", required=True, help="Path to l2arctic_locate_dataset.json"
    )
    parser.add_argument("--output", required=True, help="Output splits.json path")
    args = parser.parse_args()

    with open(args.dataset) as f:
        dataset = json.load(f)

    all_splits = {}

    for accent_key in sorted(ACCENT_SPEAKERS.keys()):
        accent_name = ACCENT_KEY_TO_NAME[accent_key]
        speakers = ACCENT_SPEAKERS[accent_key]
        pairs = load_pairs(dataset, accent_name)

        print(f"\n{'='*60}")
        print(f"{accent_key}: {len(pairs)} pairs, {len(speakers)} speakers, "
              f"{len(dataset['sentences'])} dataset sentences")

        accent_splits = generate_accent_splits(
            accent_key, pairs, speakers, dataset
        )
        all_splits[accent_key] = accent_splits

        for name, split in sorted(accent_splits.items()):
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
