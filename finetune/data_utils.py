"""
Data utilities for Qwen2-Audio LoRA finetuning.

Supports both L2-Arctic and VCTK datasets. Handles data loading,
speaker-disjoint splitting, and HuggingFace Dataset construction.
"""

import os
import json
import random
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from datasets import Dataset, DatasetDict

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# L2-Arctic constants
# ---------------------------------------------------------------------------

ACCENT_SPEAKERS = {
    "arabic":     ["ABA", "SKA", "YBAA", "ZHAA"],
    "chinese":    ["BWC", "LXC", "NCC", "TXHC"],
    "hindi":      ["ASI", "RRBI", "SVBI", "TNI"],
    "korean":     ["HJK", "HKK", "YDCK", "YKWK"],
    "spanish":    ["EBVS", "ERMS", "MBMPS", "NJS"],
    "vietnamese": ["HQTV", "PNV", "THV", "TLV"],
}

DEFAULT_TEST_SPEAKERS = {
    "arabic":     "ZHAA",
    "chinese":    "TXHC",
    "hindi":      "TNI",
    "korean":     "YKWK",
    "spanish":    "NJS",
    "vietnamese": "TLV",
}

# ---------------------------------------------------------------------------
# VCTK constants
# ---------------------------------------------------------------------------

VCTK_ACCENT_SPEAKERS = {
    "scottish": [
        "p234", "p237", "p241", "p246", "p247", "p249", "p252", "p255",
        "p260", "p262", "p263", "p264", "p265", "p271", "p272", "p275",
        "p281", "p284", "p285",
    ],
    "american": [
        "p294", "p297", "p299", "p300", "p301", "p305", "p306", "p308",
        "p310", "p311", "p318", "p329", "p330", "p333", "p334", "p339",
        "p341", "p345", "p360", "p361",
    ],
    "southafrican": ["p314", "p323", "p336", "p347"],
    "irish": ["p245", "p266", "p283", "p288", "p295", "p298", "p313", "p340", "p364"],
    "canadian": ["p302", "p303", "p307", "p312", "p316", "p317", "p343", "p363"],
    "northernirish": ["p238", "p261", "p292", "p293", "p304", "p351"],
}

VCTK_ENGLISH_SPEAKERS = [
    "p225", "p226", "p227", "p228", "p229", "p230", "p231", "p232", "p233",
    "p236", "p239", "p240", "p243", "p244", "p250", "p253", "p254", "p256",
    "p257", "p258", "p259", "p267", "p268", "p269", "p270", "p273", "p274",
    "p276", "p277", "p278", "p279", "p286",
]

VCTK_TEST_SPEAKERS = {
    "scottish": ["p234", "p241", "p249", "p275"],
    "american": ["p294", "p308", "p334", "p361"],
    "southafrican": ["p347"],
    "irish": ["p364"],
    "canadian": ["p363"],
    "northernirish": ["p351"],
}


# ---------------------------------------------------------------------------
# L2-Arctic data loading & splitting
# ---------------------------------------------------------------------------

def _load_l2arctic_speaker_data(data_dir: str, speaker_id: str) -> List[Dict]:
    speaker_dir = Path(data_dir) / speaker_id
    wav_dir = speaker_dir / "wav"
    transcript_dir = speaker_dir / "transcript"

    if not wav_dir.exists() or not transcript_dir.exists():
        logger.warning(f"Missing wav or transcript dir for {speaker_id}")
        return []

    samples = []
    for wav_file in sorted(wav_dir.glob("*.wav")):
        utterance_id = wav_file.stem
        transcript_file = transcript_dir / f"{utterance_id}.txt"

        if not transcript_file.exists():
            continue

        text = transcript_file.read_text().strip()
        if not text:
            continue

        samples.append({
            "audio": str(wav_file),
            "text": text,
            "speaker_id": speaker_id,
            "utterance_id": utterance_id,
        })

    return samples


def create_l2arctic_data_split(
    data_dir: str,
    accent: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 1234,
    test_speakers: Optional[Dict[str, str]] = None,
) -> Dict:
    """
    Create a sentence-disjoint + speaker-disjoint split for L2-Arctic.

    Sentence split (3-way, from common utterances across all 4 speakers):
      - 80% sentences -> train
      - 10% sentences -> validation
      - 10% sentences -> test

    Speaker assignment:
      - train:      3 non-test speakers x train sentences
      - validation:  3 non-test speakers x val sentences
      - test:        all 4 speakers x test sentences
    """
    if test_speakers is None:
        test_speakers = DEFAULT_TEST_SPEAKERS

    speakers = ACCENT_SPEAKERS[accent]
    test_speaker = test_speakers[accent]
    train_speakers = sorted(s for s in speakers if s != test_speaker)

    assert test_speaker in speakers
    assert len(train_speakers) == 3

    all_data = {}
    for spk in sorted(speakers):
        all_data[spk] = _load_l2arctic_speaker_data(data_dir, spk)

    utterance_sets = [set(s["utterance_id"] for s in samples) for samples in all_data.values()]
    common_utterances = sorted(set.intersection(*utterance_sets))

    rng = random.Random(seed)
    rng.shuffle(common_utterances)

    n_total = len(common_utterances)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_utt = set(common_utterances[:n_train])
    val_utt = set(common_utterances[n_train:n_train + n_val])
    test_utt = set(common_utterances[n_train + n_val:])

    train_samples = []
    val_samples = []
    test_samples = []

    for spk in train_speakers:
        for s in all_data[spk]:
            if s["utterance_id"] in train_utt:
                train_samples.append(s)
            elif s["utterance_id"] in val_utt:
                val_samples.append(s)

    for spk in sorted(speakers):
        for s in all_data[spk]:
            if s["utterance_id"] in test_utt:
                test_samples.append(s)

    split_info = {
        "accent": accent,
        "dataset": "l2arctic",
        "seed": seed,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_speaker": test_speaker,
        "train_speakers": train_speakers,
        "num_common_utterances": n_total,
        "num_train_sentences": len(train_utt),
        "num_val_sentences": len(val_utt),
        "num_test_sentences": len(test_utt),
        "num_train": len(train_samples),
        "num_val": len(val_samples),
        "num_test": len(test_samples),
        "test_utterance_ids": sorted(test_utt),
        "val_utterance_ids": sorted(val_utt),
    }

    logger.info(
        f"[{accent}] Sentences: train={len(train_utt)}, val={len(val_utt)}, "
        f"test={len(test_utt)} (from {n_total} common)"
    )
    logger.info(
        f"[{accent}] Samples: train={len(train_samples)} (3spk), "
        f"val={len(val_samples)} (3spk), test={len(test_samples)} (4spk) "
        f"(test_speaker={test_speaker})"
    )

    return {
        "train": train_samples,
        "validation": val_samples,
        "test": test_samples,
        "split_info": split_info,
    }


# Keep old name as alias for backward compatibility with prepare_data.py etc.
create_data_split = create_l2arctic_data_split


# ---------------------------------------------------------------------------
# VCTK data loading & splitting
# ---------------------------------------------------------------------------

def _load_vctk_speaker_data(vctk_root: str, speaker_id: str) -> List[Dict]:
    root = Path(vctk_root)
    wav_dir = root / "wav48_silence_trimmed" / speaker_id
    txt_dir = root / "txt" / speaker_id

    if not wav_dir.exists() or not txt_dir.exists():
        logger.warning(f"Missing wav or txt dir for {speaker_id}")
        return []

    samples = []
    for txt_file in sorted(txt_dir.glob("*.txt")):
        utterance_id = txt_file.stem
        sent_id = utterance_id.split("_")[-1]
        text = txt_file.read_text().strip()
        if not text:
            continue

        audio_file = wav_dir / f"{utterance_id}_mic1.flac"
        if not audio_file.exists():
            continue

        samples.append({
            "audio": str(audio_file),
            "text": text,
            "speaker_id": speaker_id,
            "utterance_id": utterance_id,
            "sentence_id": sent_id,
        })

    return samples


def create_vctk_data_split(
    vctk_root: str,
    accent: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 1234,
    test_speakers: Optional[Dict[str, List[str]]] = None,
) -> Dict:
    """
    Create a sentence-disjoint + speaker-disjoint split for a VCTK accent.

    Sentence split (from common utterances across all non-test speakers):
      - 80% -> train, 10% -> validation, 10% -> test

    Speaker assignment:
      - train/val: non-test speakers x their respective sentence sets
      - test:      test speakers x test sentences
    """
    if test_speakers is None:
        test_speakers = VCTK_TEST_SPEAKERS

    all_speakers = VCTK_ACCENT_SPEAKERS[accent]
    test_spk_list = test_speakers[accent]
    train_speakers = sorted(s for s in all_speakers if s not in test_spk_list)

    logger.info(f"[{accent}] Total speakers: {len(all_speakers)}, "
                f"train speakers: {len(train_speakers)}, test speakers: {len(test_spk_list)}")

    all_data = {}
    for spk in sorted(all_speakers):
        all_data[spk] = _load_vctk_speaker_data(vctk_root, spk)
        logger.info(f"  {spk}: {len(all_data[spk])} utterances")

    train_utt_sets = [
        set(s["sentence_id"] for s in all_data[spk])
        for spk in train_speakers
    ]
    common_train_sents = sorted(set.intersection(*train_utt_sets)) if train_utt_sets else []

    test_spk_utt_sets = [
        set(s["sentence_id"] for s in all_data[spk])
        for spk in test_spk_list
    ]
    common_test_spk_sents = sorted(set.intersection(*test_spk_utt_sets)) if test_spk_utt_sets else []

    usable_sents = sorted(set(common_train_sents) & set(common_test_spk_sents))

    rng = random.Random(seed)
    rng.shuffle(usable_sents)

    n_total = len(usable_sents)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_sent_ids = set(usable_sents[:n_train])
    val_sent_ids = set(usable_sents[n_train:n_train + n_val])
    test_sent_ids = set(usable_sents[n_train + n_val:])

    train_samples = []
    val_samples = []
    test_samples = []

    for spk in train_speakers:
        for s in all_data[spk]:
            if s["sentence_id"] in train_sent_ids:
                train_samples.append(s)
            elif s["sentence_id"] in val_sent_ids:
                val_samples.append(s)

    for spk in test_spk_list:
        for s in all_data[spk]:
            if s["sentence_id"] in test_sent_ids:
                test_samples.append(s)

    split_info = {
        "accent": accent,
        "dataset": "vctk",
        "seed": seed,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_speakers": test_spk_list,
        "train_speakers": train_speakers,
        "num_usable_sentences": n_total,
        "num_train_sentences": len(train_sent_ids),
        "num_val_sentences": len(val_sent_ids),
        "num_test_sentences": len(test_sent_ids),
        "num_train": len(train_samples),
        "num_val": len(val_samples),
        "num_test": len(test_samples),
        "test_sentence_ids": sorted(test_sent_ids),
        "val_sentence_ids": sorted(val_sent_ids),
    }

    logger.info(
        f"[{accent}] Sentences: train={len(train_sent_ids)}, val={len(val_sent_ids)}, "
        f"test={len(test_sent_ids)} (from {n_total} usable)"
    )
    logger.info(
        f"[{accent}] Samples: train={len(train_samples)} ({len(train_speakers)}spk), "
        f"val={len(val_samples)} ({len(train_speakers)}spk), "
        f"test={len(test_samples)} ({len(test_spk_list)}spk)"
    )

    return {
        "train": train_samples,
        "validation": val_samples,
        "test": test_samples,
        "split_info": split_info,
    }


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def build_dataset(
    samples: List[Dict],
    sample_rate: int = 16000,
    shuffle: bool = False,
    seed: int = 1234,
) -> Dataset:
    """Convert sample list to HuggingFace Dataset.

    Audio column stays as a plain file path string.
    Actual audio loading is handled in the data collator via librosa.
    """
    ds = Dataset.from_list(samples)
    if shuffle:
        ds = ds.shuffle(seed=seed)
    return ds


def save_split_info(split_info: Dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "data_split.json")
    with open(path, "w") as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)
    logger.info(f"Data split info saved to {path}")


def load_splits_from_json(splits_json: str, accent: str) -> Dict:
    """
    Load pre-generated splits from a JSON file.

    Returns: {"train": [...], "validation": [...], "test": [...], "split_info": {...}}
    """
    with open(splits_json) as f:
        all_splits = json.load(f)

    if accent not in all_splits.get("accents", {}):
        raise ValueError(f"Accent '{accent}' not found in {splits_json} "
                         f"(available: {list(all_splits.get('accents', {}).keys())})")

    accent_data = all_splits["accents"][accent]
    logger.info(
        f"[{accent}] Loaded from {splits_json}: "
        f"train={len(accent_data['train'])}, "
        f"val={len(accent_data['validation'])}, "
        f"test={len(accent_data['test'])}"
    )
    return accent_data


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

def prepare_datasets(
    accent: str,
    output_dir: str,
    data_cfg: Dict,
    seed: int = 1234,
    val_ratio: float = 0.1,
) -> DatasetDict:
    """
    Build HuggingFace DatasetDict for an accent.

    Dispatches to the appropriate dataset handler based on data_cfg["dataset"].
    If splits_json is provided and contains this accent, loads pre-generated splits.
    Otherwise falls back to on-the-fly splitting.
    """
    dataset_name = data_cfg.get("dataset", "l2arctic")
    sample_rate = data_cfg.get("sample_rate", 16000)
    custom_splits = data_cfg.get("splits_json")

    if custom_splits and os.path.exists(custom_splits):
        split = load_splits_from_json(custom_splits, accent)
    elif dataset_name == "vctk":
        vctk_root = data_cfg.get("vctk_root", "../data/vctk")
        split = create_vctk_data_split(
            vctk_root=vctk_root, accent=accent,
            val_ratio=val_ratio, seed=seed,
        )
    else:
        data_dir = data_cfg.get("data_dir")
        if not data_dir:
            raise ValueError("Must provide either splits_json or data.data_dir for L2-Arctic")
        split = create_l2arctic_data_split(
            data_dir=data_dir, accent=accent,
            val_ratio=val_ratio, seed=seed,
        )

    save_split_info(split["split_info"], output_dir)

    return DatasetDict({
        "train": build_dataset(split["train"], sample_rate),
        "validation": build_dataset(split["validation"], sample_rate),
        "test": build_dataset(split["test"], sample_rate),
    })
