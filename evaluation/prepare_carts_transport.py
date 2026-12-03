#!/usr/bin/env python3
"""Fit leakage-free CARTS transport routers from the activation cache."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import carts_transport as carts
import compute_l2arctic_mean_shifts as ms
import evaluate_l2arctic_global_steering as ge
from evaluate_l2arctic_adaptive_alpha import (
    ACCENTS, FOLDS, read_json, steering_fold, strict_key,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "experiment_outcome/carts_asr"
DEFAULT_STRICT = ROOT / "finetune/data/l2arctic_strict_aligned_splits.json"
LAYERS = (16, 17, 18, 19)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--strict-splits", type=Path, default=DEFAULT_STRICT)
    parser.add_argument("--steering-splits", type=Path, default=ge.DEFAULT_SPLITS)
    parser.add_argument("--dataset", type=Path, default=ms.DEFAULT_DATASET)
    parser.add_argument("--global-output", type=Path, default=ms.DEFAULT_OUTPUT)
    parser.add_argument("--layers", type=int, nargs="+", default=list(LAYERS))
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--router-rank", type=int, default=32)
    parser.add_argument("--residual-rank", type=int, default=16)
    return parser.parse_args()


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    args = parse_args()
    strict = read_json(args.strict_splits)
    steering = read_json(args.steering_splits)
    dataset = read_json(args.dataset)
    requested = {
        pair_id
        for accent in ACCENTS
        for fold in FOLDS
        for pair_id in steering[accent][steering_fold(fold)]["mean_shift_pair_ids"]
    }
    pairs = ms.build_pair_map(dataset, requested)
    manifest = read_json(args.global_output / "activation_cache/manifest.json")
    index = {str(Path(path).resolve()): i for i, path in enumerate(manifest["paths"])}
    activations = np.lib.format.open_memmap(
        args.global_output / "activation_cache/activations.float32.npy", mode="r"
    )

    all_diagnostics = {}
    split_evidence = {}
    for accent in ACCENTS:
        for fold in FOLDS:
            fold_name = steering_fold(fold)
            strict_part = strict["accents"][strict_key(accent, fold)]
            dev_sentences = {row["sentence_id"] for row in strict_part["validation"]}
            test_sentences = {row["sentence_id"] for row in strict_part["test"]}
            test_speakers = {row["speaker_id"] for row in strict_part["test"]}
            retained, removed = [], []
            for pair_id in steering[accent][fold_name]["mean_shift_pair_ids"]:
                pair = pairs[pair_id]
                sentence = Path(pair["accent"]["audio_path"]).stem
                accent_speaker = pair["accent"]["speaker_id"]
                if (
                    sentence in dev_sentences
                    or sentence in test_sentences
                    or accent_speaker in test_speakers
                ):
                    removed.append(pair_id)
                else:
                    retained.append(pair_id)
            accent_speakers = [pairs[x]["accent"]["speaker_id"] for x in retained]
            standard_speakers = [pairs[x]["standard"]["speaker_id"] for x in retained]
            accent_paths = [
                str(Path(pairs[x]["accent"]["audio_path"]).resolve()) for x in retained
            ]
            standard_paths = [
                str(Path(pairs[x]["standard"]["audio_path"]).resolve()) for x in retained
            ]
            aidx = np.asarray([index[x] for x in accent_paths])
            sidx = np.asarray([index[x] for x in standard_paths])
            vector_sentences = {Path(x).stem for x in accent_paths}
            vector_speakers = set(accent_speakers)
            checks = {
                "test_vs_vector_speaker_overlap": sorted(test_speakers & vector_speakers),
                "test_vs_vector_sentence_overlap": sorted(test_sentences & vector_sentences),
                "development_vs_vector_sentence_overlap": sorted(dev_sentences & vector_sentences),
            }
            if any(checks.values()) or len(retained) < 500:
                raise ValueError(f"Invalid CARTS split {accent}/{fold_name}: {checks}")

            fold_diagnostics = {}
            for layer in args.layers:
                arrays, diagnostics = carts.fit_transport(
                    np.asarray(activations[aidx, layer]),
                    np.asarray(activations[sidx, layer]),
                    accent_speakers,
                    standard_speakers,
                    n_experts=args.experts,
                    router_rank=args.router_rank,
                    residual_rank=args.residual_rank,
                )
                path = (
                    args.output / "fold_artifacts" / accent / fold_name
                    / f"layer_{layer}.npz"
                )
                carts.save_transport(path, arrays)
                fold_diagnostics[str(layer)] = diagnostics
            key = f"{accent}/{fold_name}"
            all_diagnostics[key] = fold_diagnostics
            split_evidence[key] = {
                "test_speakers": sorted(test_speakers),
                "development_utterances": len(strict_part["validation"]),
                "test_utterances": len(strict_part["test"]),
                "original_pairs": len(steering[accent][fold_name]["mean_shift_pair_ids"]),
                "removed_pairs": len(removed),
                "retained_pairs": len(retained),
                "accent_training_speakers": sorted(set(accent_speakers)),
                "canonical_speakers": sorted(set(standard_speakers)),
                "checks": checks,
            }

    atomic_json(args.output / "transport_diagnostics.json", all_diagnostics)
    atomic_json(args.output / "split_evidence.json", split_evidence)
    atomic_json(args.output / "preparation_manifest.json", {
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "method": "CARTS-ASR canonical-activation residual transport with safe routing",
        "layers": args.layers,
        "experts": args.experts,
        "router_rank": args.router_rank,
        "residual_rank": args.residual_rank,
        "canonical_speaker_centering": True,
        "router_labels": "unsupervised K-means modes of paired canonical residuals",
        "inference_labels": "none",
        "folds": split_evidence,
    })
    print(f"Prepared {len(all_diagnostics)} folds under {args.output}")


if __name__ == "__main__":
    main()
