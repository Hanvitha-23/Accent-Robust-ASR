#!/usr/bin/env python3
"""
Compute mean shift vectors for a specific leave-out split.

Loads the model, captures audio_tower layer activations for pairs specified
in mean_shift_pair_ids, and computes mean_shift = mean(standard) - mean(accent).

Usage:
    python compute_mean_shift.py \
        --splits ../../experiment_outcome/leaveout_vctk/splits.json \
        --dataset ../../data/vctk_locate_dataset.json \
        --accent scottish \
        --split-name leave_both \
        --output-dir ../../experiment_outcome/leaveout_vctk/single_sweep/scottish/leave_both
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict

import librosa
import numpy as np
import torch
from tqdm import tqdm
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("compute_mean_shift")

MODEL_NAME = "Qwen/Qwen2-Audio-7B"
SAMPLE_RATE = 16000
N_LAYERS = 32
PROMPT_TEMPLATE = "<|audio_bos|><|AUDIO|><|audio_eos|>Identify the words spoken by the speaker and transcribe:"


def load_model(device="cuda:0"):
    logger.info(f"Loading model: {MODEL_NAME}")
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)
    return model, processor


def capture_all_layers(model, processor, audio_path: str, device) -> Dict[str, torch.Tensor]:
    """Forward pass and capture mean-pooled activations from all 32 audio_tower layers."""
    audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE)
    inputs = processor(
        text=[PROMPT_TEMPLATE], audio=[audio], sampling_rate=SAMPLE_RATE,
        return_tensors="pt", padding=True,
    )
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    captured = {}
    handles = []

    for i in range(N_LAYERS):
        layer_name = f"audio_tower.layers.{i}"
        module = model.audio_tower.layers[i]

        def make_hook(name):
            def hook_fn(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[name] = h.float().mean(dim=1).squeeze(0).detach().cpu()
            return hook_fn

        handles.append(module.register_forward_hook(make_hook(layer_name)))

    with torch.no_grad():
        model.generate(
            **inputs, max_new_tokens=1, do_sample=False, num_beams=1,
        )

    for h in handles:
        h.remove()

    return captured


def main():
    parser = argparse.ArgumentParser(description="Compute mean shift vectors for a leave-out split")
    parser.add_argument("--splits", required=True, help="Path to splits.json")
    parser.add_argument("--dataset", required=True, help="Path to vctk_locate_dataset.json")
    parser.add_argument("--accent", required=True, type=str)
    parser.add_argument("--split-name", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    with open(args.splits) as f:
        splits = json.load(f)
    with open(args.dataset) as f:
        dataset = json.load(f)

    split = splits[args.accent][args.split_name]
    ms_pair_ids = set(split["mean_shift_pair_ids"])

    pair_map = {}
    for sid, sdata in dataset["sentences"].items():
        for p in sdata["pairs"]:
            if p["pair_id"] in ms_pair_ids:
                pair_map[p["pair_id"]] = p

    ms_pairs = [pair_map[pid] for pid in split["mean_shift_pair_ids"] if pid in pair_map]
    logger.info(f"Split: {args.split_name}, condition: {split['condition']}")
    logger.info(f"Mean shift pairs: {len(ms_pairs)}")
    logger.info(f"Held-out speakers: {split.get('held_out_speakers', [])}")

    model, processor = load_model(args.device)
    device = next(model.parameters()).device

    layer_accum_accent = {f"audio_tower.layers.{i}": [] for i in range(N_LAYERS)}
    layer_accum_standard = {f"audio_tower.layers.{i}": [] for i in range(N_LAYERS)}
    errors = 0

    logger.info("Capturing accent activations...")
    for pair in tqdm(ms_pairs, desc="Accent"):
        try:
            acts = capture_all_layers(model, processor, pair["accent"]["audio_path"], device)
            for layer_name, act in acts.items():
                layer_accum_accent[layer_name].append(act.numpy())
        except Exception as e:
            errors += 1
            if errors <= 3:
                logger.warning(f"Failed on {pair['pair_id']} (accent): {e}")

    logger.info("Capturing standard activations...")
    for pair in tqdm(ms_pairs, desc="Standard"):
        try:
            acts = capture_all_layers(model, processor, pair["standard"]["audio_path"], device)
            for layer_name, act in acts.items():
                layer_accum_standard[layer_name].append(act.numpy())
        except Exception as e:
            errors += 1
            if errors <= 3:
                logger.warning(f"Failed on {pair['pair_id']} (standard): {e}")

    if errors > 0:
        logger.warning(f"Total capture errors: {errors}")

    output_dir = Path(args.output_dir)
    ms_dir = output_dir / "mean_shift_vectors"
    ms_dir.mkdir(parents=True, exist_ok=True)

    n_computed = 0
    norms = {}
    for i in range(N_LAYERS):
        layer_name = f"audio_tower.layers.{i}"
        acts_a = layer_accum_accent[layer_name]
        acts_s = layer_accum_standard[layer_name]
        if len(acts_a) == 0 or len(acts_s) == 0:
            logger.warning(f"No activations for {layer_name}, skipping")
            continue

        mean_accent = np.mean(acts_a, axis=0)
        mean_standard = np.mean(acts_s, axis=0)
        mean_shift = mean_standard - mean_accent

        np.save(ms_dir / f"audio_tower_layers_{i}.npy", mean_shift)
        norms[layer_name] = float(np.linalg.norm(mean_shift))
        n_computed += 1

    info = {
        "split_name": args.split_name,
        "accent": args.accent,
        "condition": split["condition"],
        "held_out_speakers": split.get("held_out_speakers", []),
        "n_mean_shift_pairs": len(ms_pairs),
        "n_layers_computed": n_computed,
        "n_capture_errors": errors,
        "layer_norms": norms,
    }
    with open(output_dir / "split_info.json", "w") as f:
        json.dump(info, f, indent=2)

    logger.info(f"Saved {n_computed} mean shift vectors to {ms_dir}")


if __name__ == "__main__":
    main()
