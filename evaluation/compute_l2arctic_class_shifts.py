#!/usr/bin/env python3
"""Compute oracle phone-class-conditioned L2-ARCTIC steering directions.

The cache pools layer-18 encoder frames by a disjoint articulatory partition.
L2-ARCTIC TextGrids and CMU-ARCTIC LAB files supply the phone timing. This is
an oracle-alignment experiment, not a deployable alignment-free method.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from compute_l2arctic_mean_shifts import (
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    DEFAULT_OUTPUT,
    DEFAULT_SPLITS,
    HIDDEN_SIZE,
    SAMPLE_RATE,
    atomic_json,
    atomic_npy,
    build_pair_map,
    load_audio,
    load_json,
    load_model,
    make_audio_attention_mask,
    select_splits,
)

LAYER = 18
FRAME_SECONDS = 0.020
FRAME_OFFSET_SECONDS = 0.010
CLASSES = (
    "stop",
    "fricative",
    "affricate",
    "nasal",
    "approximant_liquid",
    "vowel",
    "silence_other",
)
STOPS = {"P", "B", "T", "D", "K", "G", "DX", "Q"}
FRICATIVES = {"F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH"}
AFFRICATES = {"CH", "JH"}
NASALS = {"M", "N", "NG", "EM", "EN", "NX"}
APPROXIMANTS = {"L", "R", "W", "Y", "EL"}
VOWELS = {"IY", "IH", "EY", "EH", "AE", "IX", "AH", "ER", "AX", "AXR", "UW", "UH", "OW", "AO", "AA", "UX", "AY", "AW", "OY"}


def phone_class(phone: str):
    phone = re.sub(r"[0-9*]", "", phone.strip().upper())
    for index, inventory in enumerate(
        (
            STOPS, FRICATIVES, AFFRICATES, NASALS, APPROXIMANTS, VOWELS,
        )
    ):
        if phone in inventory:
            return index
    # Silence, closures, noise labels, and unknown aligned phones share a
    # declared fallback class. Padded frames beyond the alignment remain zero.
    return CLASSES.index("silence_other")


def textgrid_intervals(path: Path):
    text = path.read_text(errors="replace")
    start = text.find('name = "phones"')
    if start < 0:
        raise ValueError(f"phones tier missing: {path}")
    block = text[start:]
    nxt = re.search(r"\n\s*item \[\d+\]:", block[1:])
    if nxt:
        block = block[: nxt.start() + 1]
    pattern = re.compile(
        r'intervals \[\d+\]:\s*\n\s*xmin = ([0-9.eE+-]+)\s*\n'
        r'\s*xmax = ([0-9.eE+-]+)\s*\n\s*text = "(.*?)"',
        re.S,
    )
    return [(float(m.group(1)), float(m.group(2)), m.group(3).split(",", 1)[0]) for m in pattern.finditer(block)]


def lab_intervals(path: Path):
    result = []
    start = 0.0
    for line in path.read_text(errors="replace").splitlines():
        fields = line.split()
        if len(fields) < 3 or fields[0] == "#":
            continue
        end = float(fields[0])
        result.append((start, end, fields[-1]))
        start = end
    return result


def alignment_path(audio_path: str):
    audio = Path(audio_path)
    if "l2arctic" in audio.parts:
        return audio.parents[1] / "textgrid" / f"{audio.stem}.TextGrid", "textgrid"
    if "cmu_arctic" in audio.parts:
        return audio.parents[1] / "lab" / f"{audio.stem}.lab", "lab"
    raise ValueError(f"unsupported audio path: {audio}")


def class_mask(audio_path: str, frames: int = 1500):
    path, kind = alignment_path(audio_path)
    intervals = textgrid_intervals(path) if kind == "textgrid" else lab_intervals(path)
    mask = np.zeros((len(CLASSES), frames), dtype=np.bool_)
    times = np.arange(frames) * FRAME_SECONDS + FRAME_OFFSET_SECONDS
    for xmin, xmax, phone in intervals:
        group = phone_class(phone)
        if group is not None:
            mask[group] |= (times >= xmin) & (times < xmax)
    if np.any(mask.sum(axis=0) > 1):
        raise ValueError(f"overlapping class assignments in {path}")
    return mask


def prepare_cache(output: Path, paths: list[str]):
    cache = output / "class_activation_cache_l18"
    cache.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": 1,
        "layer": LAYER,
        "classes": list(CLASSES),
        "frame_seconds": FRAME_SECONDS,
        "frame_offset_seconds": FRAME_OFFSET_SECONDS,
        "shape": [len(paths), len(CLASSES), HIDDEN_SIZE],
        "paths": paths,
    }
    manifest_path = cache / "manifest.json"
    if manifest_path.exists():
        if load_json(manifest_path) != manifest:
            raise ValueError(f"cache manifest mismatch: {manifest_path}")
        means = np.lib.format.open_memmap(cache / "class_means.float32.npy", mode="r+")
        counts = np.load(cache / "frame_counts.int32.npy")
        completed = np.load(cache / "completed.npy")
    else:
        means = np.lib.format.open_memmap(
            cache / "class_means.float32.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(paths), len(CLASSES), HIDDEN_SIZE),
        )
        means[:] = np.nan
        means.flush()
        counts = np.zeros((len(paths), len(CLASSES)), dtype=np.int32)
        completed = np.zeros(len(paths), dtype=np.bool_)
        atomic_npy(cache / "frame_counts.int32.npy", counts)
        atomic_npy(cache / "completed.npy", completed)
        atomic_json(manifest_path, manifest)
    return cache, means, counts, completed


def populate(paths, cache, means, counts, completed, model_path, maximum_files=None):
    remaining = np.flatnonzero(~completed)
    if maximum_files is not None:
        remaining = remaining[:maximum_files]
    if not len(remaining):
        return {"processed_now": 0, "elapsed_seconds": 0.0, "gpu_names": {}}
    model, processor, gpu_names = load_model(model_path)
    tower = model.audio_tower
    current = {"mask": None, "pooled": None, "counts": None}

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        mask = current["mask"].to(hidden.device)
        pooled = torch.full((len(CLASSES), HIDDEN_SIZE), torch.nan, dtype=torch.float32)
        frame_counts = mask.sum(dim=1).cpu().numpy().astype(np.int32)
        for group in range(len(CLASSES)):
            if frame_counts[group]:
                pooled[group] = hidden[0, mask[group]].float().mean(dim=0).cpu()
        current["pooled"] = pooled.numpy()
        current["counts"] = frame_counts

    handle = tower.layers[LAYER].register_forward_hook(hook)
    started = time.perf_counter()
    processed = 0
    try:
        for index in tqdm(remaining, desc="Class-pooled L18 activations", unit="file"):
            audio = load_audio(paths[index])
            mask = class_mask(paths[index])
            current["mask"] = torch.from_numpy(mask)
            features = processor.feature_extractor(
                [audio], sampling_rate=SAMPLE_RATE, return_tensors="pt", padding="max_length", return_attention_mask=True
            )
            input_features = features.input_features.to(tower.device, dtype=tower.dtype)
            feature_mask = features.attention_mask.to(tower.device)
            attention_mask = make_audio_attention_mask(tower, input_features, feature_mask)
            with torch.inference_mode():
                tower(input_features, attention_mask=attention_mask)
            if current["pooled"] is None:
                raise RuntimeError("layer hook did not run")
            means[index] = current["pooled"]
            counts[index] = current["counts"]
            means.flush()
            completed[index] = True
            processed += 1
            if processed % 10 == 0 or processed == len(remaining):
                atomic_npy(cache / "frame_counts.int32.npy", counts)
                atomic_npy(cache / "completed.npy", completed)
    finally:
        handle.remove()
    elapsed = time.perf_counter() - started
    return {
        "processed_now": processed,
        "elapsed_seconds": elapsed,
        "files_per_second": processed / elapsed,
        "gpu_names": gpu_names,
    }


def form_directions(selected_splits, pairs, path_index, means, counts, output, extraction):
    for (accent, fold), split in selected_splits.items():
        ids = split["mean_shift_pair_ids"]
        accent_indices = np.asarray([path_index[pairs[x]["accent"]["audio_path"]] for x in ids])
        standard_indices = np.asarray([path_index[pairs[x]["standard"]["audio_path"]] for x in ids])
        vector_dir = output / "class_aware_vectors_l18" / accent / fold / "class_shift_vectors"
        vector_dir.mkdir(parents=True, exist_ok=True)
        info = {
            "accent": accent,
            "fold": fold,
            "layer": LAYER,
            "classes": list(CLASSES),
            "oracle_phone_alignment": True,
            "groups": {},
            "extraction": extraction,
        }
        for group, name in enumerate(CLASSES):
            valid = (counts[accent_indices, group] > 0) & (counts[standard_indices, group] > 0)
            if not valid.any():
                raise ValueError(f"no paired examples for {accent}/{fold}/{name}")
            av = means[accent_indices[valid], group]
            sv = means[standard_indices[valid], group]
            if not np.isfinite(av).all() or not np.isfinite(sv).all():
                raise ValueError(f"invalid cached means for {accent}/{fold}/{name}")
            direction = (np.mean(sv, axis=0, dtype=np.float64) - np.mean(av, axis=0, dtype=np.float64)).astype(np.float32)
            atomic_npy(vector_dir / f"{name}.npy", direction)
            info["groups"][name] = {
                "paired_utterances": int(valid.sum()),
                "accent_frames": int(counts[accent_indices[valid], group].sum()),
                "standard_frames": int(counts[standard_indices[valid], group].sum()),
                "vector_norm": float(np.linalg.norm(direction)),
            }
        atomic_json(vector_dir.parent / "split_info.json", info)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--global-output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-files", type=int)
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()

    selected = select_splits(load_json(args.splits), list(ACCENTS := ("arabic", "hindi", "spanish")), "leave_both_fold")
    requested = {x for split in selected.values() for x in split["mean_shift_pair_ids"]}
    pairs = build_pair_map(load_json(args.dataset), requested)
    global_manifest = load_json(args.global_output / "activation_cache/manifest.json")
    paths = global_manifest["paths"]
    cache, means, counts, completed = prepare_cache(args.global_output, paths)
    started = datetime.now(timezone.utc).isoformat()
    stats = populate(paths, cache, means, counts, completed, args.model, args.max_files)
    extraction = {
        "started_at_utc": started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(args.model.resolve()),
        "layer": LAYER,
        "classes": list(CLASSES),
        "n_paths": len(paths),
        "n_complete": int(completed.sum()),
        "run_stats": stats,
        "software": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }
    atomic_json(args.global_output / "class_aware_extraction_run.json", extraction)
    if args.extract_only:
        return
    if not completed.all():
        raise RuntimeError("class activation cache incomplete; rerun to resume")
    form_directions(selected, pairs, {p: i for i, p in enumerate(paths)}, means, counts, args.global_output, extraction)
    print(f"wrote class-aware L18 directions under {args.global_output}")


if __name__ == "__main__":
    main()
