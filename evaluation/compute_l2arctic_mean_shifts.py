#!/usr/bin/env python3
"""Compute strict L2-ARCTIC mean-shift vectors with a resumable cache.

This reproduces the repository's original activation definition while avoiding
an unnecessary language-model generation for every member of every fold:

    shift[layer] = mean(standard activation) - mean(accent activation)

Each activation is the mean over the full output sequence of one of the 32
Qwen2-Audio encoder layers.  The lightweight encoder call in this script has
been checked to be bit-for-bit identical to the original single-utterance
``model.generate(max_new_tokens=1)`` hook path.

The split files contain repeated audio paths across folds.  Activations are
therefore cached once in a NumPy memmap and reused, while pair multiplicity is
preserved when fold means are formed.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLITS = PROJECT_ROOT / "experiment_outcome/steering_l2arctic/splits.json"
DEFAULT_DATASET = PROJECT_ROOT / "data/l2arctic_locate_dataset.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "experiment_outcome/global_steering_l2arctic"
DEFAULT_MODEL = (
    PROJECT_ROOT
    / ".cache/huggingface/models--Qwen--Qwen2-Audio-7B/snapshots/"
    "dd84470756e6277a71d4d7188773a43cde92696e"
)
SAMPLE_RATE = 16_000
N_LAYERS = 32
HIDDEN_SIZE = 1_280
CACHE_FORMAT_VERSION = 1


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
LOGGER = logging.getLogger("compute_l2arctic_mean_shifts")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-base", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--accents",
        nargs="+",
        default=["arabic", "hindi", "spanish"],
        help="Accent keys to process.",
    )
    parser.add_argument(
        "--split-prefix",
        default="leave_both_fold",
        help="Only split names beginning with this prefix are processed.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Extraction batch size. One exactly matches the original code path.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Process at most this many currently uncached files (smoke/resume test).",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Populate the cache without requiring it to be complete or making shifts.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def atomic_npy(path: Path, value: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, value)
    os.replace(temporary, path)


def select_splits(
    splits: dict[str, Any], accents: list[str], split_prefix: str
) -> dict[tuple[str, str], dict[str, Any]]:
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    for accent in accents:
        if accent not in splits:
            raise KeyError(f"Accent {accent!r} is absent from {list(splits)}")
        for split_name, split in sorted(splits[accent].items()):
            if split_name.startswith(split_prefix):
                selected[(accent, split_name)] = split
    if not selected:
        raise ValueError(f"No splits begin with {split_prefix!r}")
    return selected


def build_pair_map(dataset: dict[str, Any], requested_ids: set[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for sentence in dataset["sentences"].values():
        for pair in sentence["pairs"]:
            pair_id = pair["pair_id"]
            if pair_id in requested_ids:
                if pair_id in result:
                    raise ValueError(f"Duplicate requested pair ID: {pair_id}")
                result[pair_id] = pair
    missing = requested_ids - result.keys()
    if missing:
        preview = ", ".join(sorted(missing)[:5])
        raise ValueError(f"Dataset is missing {len(missing)} requested pair IDs: {preview}")
    return result


def load_audio(path: str) -> np.ndarray:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError(f"Expected mono audio at {path}, got shape {audio.shape}")
    if sample_rate != SAMPLE_RATE:
        audio = soxr.resample(audio, sample_rate, SAMPLE_RATE, quality="HQ")
    return np.asarray(audio, dtype=np.float32)


def model_device_map() -> tuple[dict[int, str], dict[str, str]]:
    gpu_count = torch.cuda.device_count()
    if gpu_count < 1:
        raise RuntimeError("CUDA is required")
    maximum = {index: "9GiB" for index in range(gpu_count)}
    maximum["cpu"] = "64GiB"
    return maximum, {str(i): torch.cuda.get_device_name(i) for i in range(gpu_count)}


def load_model(model_path: Path):
    maximum, gpu_names = model_device_map()
    LOGGER.info("Loading %s across %d GPU(s): %s", model_path, len(gpu_names), gpu_names)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.float16,
        device_map="auto",
        max_memory=maximum,
        low_cpu_mem_usage=True,
    ).eval()
    return model, processor, gpu_names


def make_audio_attention_mask(
    audio_tower: torch.nn.Module,
    input_features: torch.Tensor,
    feature_attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Reproduce Qwen2AudioForConditionalGeneration.forward exactly."""
    audio_feat_lengths, _ = audio_tower._get_feat_extract_output_lengths(
        feature_attention_mask.sum(-1)
    )
    batch_size, _, maximum_mel_length = input_features.shape
    maximum_sequence_length = (maximum_mel_length - 2) // 2 + 1
    sequence = (
        torch.arange(
            maximum_sequence_length,
            dtype=audio_feat_lengths.dtype,
            device=audio_feat_lengths.device,
        )
        .unsqueeze(0)
        .expand(batch_size, maximum_sequence_length)
    )
    padding_mask = sequence >= audio_feat_lengths.unsqueeze(1)
    boolean_mask = padding_mask.view(batch_size, 1, 1, maximum_sequence_length).expand(
        batch_size, 1, maximum_sequence_length, maximum_sequence_length
    )
    attention_mask = boolean_mask.to(
        dtype=audio_tower.conv1.weight.dtype,
        device=audio_tower.conv1.weight.device,
    )
    attention_mask[boolean_mask] = float("-inf")
    return attention_mask


def extract_batch(model, processor, audio_batch: list[np.ndarray]) -> np.ndarray:
    captured: list[torch.Tensor | None] = [None] * N_LAYERS
    handles = []
    for layer_index, layer in enumerate(model.audio_tower.layers):
        def hook(_module, _inputs, output, index=layer_index):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[index] = hidden.float().mean(dim=1).detach().cpu()

        handles.append(layer.register_forward_hook(hook))

    try:
        features = processor.feature_extractor(
            audio_batch,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding="max_length",
            return_attention_mask=True,
        )
        tower = model.audio_tower
        input_features = features.input_features.to(tower.device, dtype=tower.dtype)
        feature_attention_mask = features.attention_mask.to(tower.device)
        attention_mask = make_audio_attention_mask(
            tower, input_features, feature_attention_mask
        )
        with torch.inference_mode():
            tower(input_features, attention_mask=attention_mask)
    finally:
        for handle in handles:
            handle.remove()

    if any(value is None for value in captured):
        missing = [i for i, value in enumerate(captured) if value is None]
        raise RuntimeError(f"Hooks did not capture encoder layers: {missing}")
    result = torch.stack(captured, dim=1).numpy()
    expected = (len(audio_batch), N_LAYERS, HIDDEN_SIZE)
    if result.shape != expected:
        raise ValueError(f"Activation shape {result.shape} != {expected}")
    if not np.isfinite(result).all():
        raise ValueError("Non-finite activation detected")
    return result


def prepare_cache(
    cache_dir: Path, paths: list[str], model_path: Path
) -> tuple[np.memmap, np.ndarray, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    activations_path = cache_dir / "activations.float32.npy"
    completed_path = cache_dir / "completed.npy"
    expected_manifest = {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "model_path": str(model_path.resolve()),
        "dtype": "float32",
        "shape": [len(paths), N_LAYERS, HIDDEN_SIZE],
        "pooling": "unmasked_mean_over_full_encoder_sequence",
        "sample_rate": SAMPLE_RATE,
        "paths": paths,
    }

    if manifest_path.exists():
        actual = load_json(manifest_path)
        if actual != expected_manifest:
            raise ValueError(
                f"Cache manifest mismatch at {manifest_path}; use a different output base"
            )
        if not activations_path.exists() or not completed_path.exists():
            raise ValueError("Cache manifest exists but cache data files are incomplete")
        activations = np.lib.format.open_memmap(activations_path, mode="r+")
        completed = np.load(completed_path)
    else:
        activations = np.lib.format.open_memmap(
            activations_path,
            mode="w+",
            dtype=np.float32,
            shape=(len(paths), N_LAYERS, HIDDEN_SIZE),
        )
        activations.flush()
        completed = np.zeros(len(paths), dtype=np.bool_)
        atomic_npy(completed_path, completed)
        atomic_json(manifest_path, expected_manifest)

    if activations.shape != (len(paths), N_LAYERS, HIDDEN_SIZE):
        raise ValueError(f"Invalid activation cache shape: {activations.shape}")
    if completed.shape != (len(paths),) or completed.dtype != np.bool_:
        raise ValueError("Invalid completion bitmap")
    return activations, completed, completed_path


def populate_cache(
    paths: list[str],
    activations: np.memmap,
    completed: np.ndarray,
    completed_path: Path,
    model_path: Path,
    batch_size: int,
    maximum_files: int | None,
) -> dict[str, Any]:
    remaining = np.flatnonzero(~completed)
    if maximum_files is not None:
        remaining = remaining[:maximum_files]
    if not len(remaining):
        LOGGER.info("Activation cache already contains every requested item")
        return {"processed_now": 0, "elapsed_seconds": 0.0, "gpu_names": {}}

    model, processor, gpu_names = load_model(model_path)
    started = time.perf_counter()
    processed = 0
    progress = tqdm(total=len(remaining), desc="Encoder activations", unit="file")
    for start in range(0, len(remaining), batch_size):
        indices = remaining[start : start + batch_size]
        batch = [load_audio(paths[index]) for index in indices]
        values = extract_batch(model, processor, batch)
        activations[indices] = values
        activations.flush()
        completed[indices] = True
        atomic_npy(completed_path, completed)
        processed += len(indices)
        progress.update(len(indices))
    progress.close()
    elapsed = time.perf_counter() - started
    return {
        "processed_now": processed,
        "elapsed_seconds": elapsed,
        "files_per_second": processed / elapsed,
        "gpu_names": gpu_names,
    }


def form_mean_shifts(
    selected_splits: dict[tuple[str, str], dict[str, Any]],
    pair_map: dict[str, Any],
    path_to_index: dict[str, int],
    activations: np.memmap,
    output_base: Path,
    extraction_metadata: dict[str, Any],
) -> None:
    for (accent, split_name), split in selected_splits.items():
        pair_ids = split["mean_shift_pair_ids"]
        accent_indices = np.asarray(
            [path_to_index[pair_map[pair_id]["accent"]["audio_path"]] for pair_id in pair_ids]
        )
        standard_indices = np.asarray(
            [path_to_index[pair_map[pair_id]["standard"]["audio_path"]] for pair_id in pair_ids]
        )

        # float64 accumulation avoids adding avoidable error to the cached float32
        # activations.  Saved vectors remain float32, matching the original script.
        mean_accent = np.mean(activations[accent_indices], axis=0, dtype=np.float64)
        mean_standard = np.mean(activations[standard_indices], axis=0, dtype=np.float64)
        shifts = (mean_standard - mean_accent).astype(np.float32)

        split_dir = output_base / accent / split_name
        vector_dir = split_dir / "mean_shift_vectors"
        vector_dir.mkdir(parents=True, exist_ok=True)
        norms: dict[str, float] = {}
        for layer in range(N_LAYERS):
            vector_path = vector_dir / f"audio_tower_layers_{layer}.npy"
            atomic_npy(vector_path, shifts[layer])
            norms[f"audio_tower.layers.{layer}"] = float(np.linalg.norm(shifts[layer]))

        accent_counts = Counter(accent_indices.tolist())
        standard_counts = Counter(standard_indices.tolist())
        info = {
            "split_name": split_name,
            "accent": accent,
            "condition": split["condition"],
            "held_out_speakers": split.get("held_out_speakers", []),
            "n_mean_shift_pairs": len(pair_ids),
            "n_unique_accent_audio": len(accent_counts),
            "n_unique_standard_audio": len(standard_counts),
            "pair_multiplicity_preserved": True,
            "n_layers_computed": N_LAYERS,
            "n_capture_errors": 0,
            "layer_norms": norms,
            "activation_definition": {
                "pooling": "unmasked mean across the full layer output sequence",
                "direction": "mean(standard) - mean(accent)",
                "saved_dtype": "float32",
            },
            "extraction": extraction_metadata,
        }
        atomic_json(split_dir / "split_info.json", info)
        LOGGER.info(
            "Saved %s/%s: %d pairs, %d accent files, %d standard files",
            accent,
            split_name,
            len(pair_ids),
            len(accent_counts),
            len(standard_counts),
        )


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    started_at = datetime.now(timezone.utc).isoformat()
    splits = load_json(args.splits)
    selected = select_splits(splits, args.accents, args.split_prefix)
    requested_ids = {
        pair_id
        for split in selected.values()
        for pair_id in split["mean_shift_pair_ids"]
    }
    LOGGER.info(
        "Selected %d splits containing %d unique pair IDs",
        len(selected),
        len(requested_ids),
    )
    pair_map = build_pair_map(load_json(args.dataset), requested_ids)
    paths = sorted(
        {
            pair[side]["audio_path"]
            for pair in pair_map.values()
            for side in ("accent", "standard")
        }
    )
    missing_paths = [path for path in paths if not Path(path).is_file()]
    if missing_paths:
        preview = "\n".join(missing_paths[:5])
        raise FileNotFoundError(f"{len(missing_paths)} audio files are absent:\n{preview}")
    LOGGER.info("Activation cache requires %d unique audio files", len(paths))

    cache_dir = args.output_base / "activation_cache"
    activations, completed, completed_path = prepare_cache(cache_dir, paths, args.model)
    run_stats = populate_cache(
        paths,
        activations,
        completed,
        completed_path,
        args.model,
        args.batch_size,
        args.max_files,
    )
    n_complete = int(completed.sum())
    extraction_metadata = {
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(args.model.resolve()),
        "torch_dtype": "float16",
        "activation_cache_dtype": "float32",
        "batch_size": args.batch_size,
        "strict_single_item_equivalence": args.batch_size == 1,
        "n_unique_audio": len(paths),
        "n_cached_audio": n_complete,
        "run_stats": run_stats,
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "numpy": np.__version__,
        },
    }
    atomic_json(args.output_base / "extraction_run.json", extraction_metadata)
    LOGGER.info("Cache status: %d/%d complete", n_complete, len(paths))

    if args.extract_only:
        return
    if n_complete != len(paths):
        raise RuntimeError(
            "Activation cache is incomplete; rerun without --max-files to resume before "
            "forming mean shifts"
        )
    form_mean_shifts(
        selected,
        pair_map,
        {path: index for index, path in enumerate(paths)},
        activations,
        args.output_base,
        extraction_metadata,
    )


if __name__ == "__main__":
    main()
