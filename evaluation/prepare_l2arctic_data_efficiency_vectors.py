#!/usr/bin/env python3
"""Create reproducible nested-subsample steering vectors from cached activations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np

ACCENTS = ("arabic", "hindi", "spanish")
SIZES = (25, 50, 100, 250, 500, 1000)


def atomic_npy(path: Path, value: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, value)
    temporary.replace(path)


def stable_seed(accent: str, fold: str, seed: int):
    digest = hashlib.sha256(f"{accent}|{fold}".encode()).digest()
    return seed + int.from_bytes(digest[:4], "little")


def pair_map(dataset, requested):
    found = {}
    for sentence in dataset["sentences"].values():
        for pair in sentence["pairs"]:
            if pair["pair_id"] in requested:
                found[pair["pair_id"]] = pair
    missing = requested - found.keys()
    if missing:
        raise ValueError(f"missing {len(missing)} requested pairs")
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--seed", type=int, default=2025701053)
    args = parser.parse_args()
    repo = args.repo.resolve()
    global_root = repo / "experiment_outcome/global_steering_l2arctic"
    output = global_root / "data_efficiency"
    output.mkdir(parents=True, exist_ok=True)

    splits = json.loads((repo / "experiment_outcome/steering_l2arctic/splits.json").read_text())
    requested = {
        pair_id
        for accent in ACCENTS
        for fold in range(1, 5)
        for pair_id in splits[accent][f"leave_both_fold{fold}"]["mean_shift_pair_ids"]
    }
    dataset = json.loads((repo / "data/l2arctic_locate_dataset.json").read_text())
    pairs = pair_map(dataset, requested)
    cache = global_root / "activation_cache"
    cache_manifest = json.loads((cache / "manifest.json").read_text())
    paths = cache_manifest["paths"]
    path_index = {path: i for i, path in enumerate(paths)}
    activations = np.load(cache / "activations.float32.npy", mmap_mode="r")
    completed = np.load(cache / "completed.npy")
    assert activations.shape == (len(paths), 32, 1280)
    assert completed.all()

    manifest = {
        "seed": args.seed,
        "sizes": list(SIZES),
        "nested_prefixes": True,
        "direction": "mean(standard) - mean(accent)",
        "activation_cache": str(cache.resolve()),
        "splits": {},
    }
    stability = []
    for accent in ACCENTS:
        for fold_number in range(1, 5):
            fold = f"leave_both_fold{fold_number}"
            pair_ids = list(splits[accent][fold]["mean_shift_pair_ids"])
            assert len(pair_ids) == 1000 and len(set(pair_ids)) == 1000
            random.Random(stable_seed(accent, fold, args.seed)).shuffle(pair_ids)
            manifest["splits"][f"{accent}/{fold}"] = {
                "permutation": pair_ids,
                "held_out_speakers": splits[accent][fold].get("held_out_speakers", []),
            }
            full_direction = None
            for size in SIZES:
                selected = pair_ids[:size]
                accent_ids = np.asarray([path_index[pairs[p]["accent"]["audio_path"]] for p in selected])
                standard_ids = np.asarray([path_index[pairs[p]["standard"]["audio_path"]] for p in selected])
                shift = (
                    np.mean(activations[standard_ids], axis=0, dtype=np.float64)
                    - np.mean(activations[accent_ids], axis=0, dtype=np.float64)
                ).astype(np.float32)
                vector_dir = output / f"vectors_n{size:04d}" / accent / fold / "mean_shift_vectors"
                for layer in range(32):
                    atomic_npy(vector_dir / f"audio_tower_layers_{layer}.npy", shift[layer])
                info = {
                    "accent": accent,
                    "fold": fold,
                    "n_pairs": size,
                    "nested_seed": args.seed,
                    "pair_ids": selected,
                    "n_unique_accent_audio": int(len(set(accent_ids.tolist()))),
                    "n_unique_standard_audio": int(len(set(standard_ids.tolist()))),
                    "layer_norms": [float(np.linalg.norm(shift[layer])) for layer in range(32)],
                }
                (vector_dir.parent / "split_info.json").write_text(json.dumps(info, indent=2) + "\n")
                if size == 1000:
                    full_direction = shift.copy()
                stability.append((accent, fold, size, shift))
            assert full_direction is not None

    # Compute similarity to the nested 1,000-pair direction for each fold/layer.
    full = {(a, f): x for a, f, n, x in stability if n == 1000}
    rows = []
    for accent, fold, size, shift in stability:
        target = full[(accent, fold)]
        for layer in range(32):
            x, y = shift[layer], target[layer]
            cosine = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))
            rows.append(
                {
                    "accent": accent,
                    "fold": fold,
                    "pairs": size,
                    "layer": layer,
                    "cosine_to_n1000": cosine,
                    "vector_norm": float(np.linalg.norm(x)),
                }
            )
    with (output / "direction_stability.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "subset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(SIZES) * 12 * 32} vectors and {len(rows)} stability rows to {output}")


if __name__ == "__main__":
    main()
