"""
Evaluation script for Qwen2-Audio LoRA finetuning experiments.

Supports:
  1. Evaluating a LoRA-finetuned model on the test set (--adapter_path)
  2. Evaluating the base model without finetuning (--baseline)

Usage:
    # Evaluate finetuned model
    python evaluate.py --config config/l2arctic_config.yaml --accent arabic \
        --adapter_path ../experiment_outcome/finetune/exp1_all_layers/arabic

    # Evaluate baseline (no finetune)
    python evaluate.py --config config/l2arctic_config.yaml --accent arabic --baseline
"""

import argparse
import json
import logging
import os
import sys
from typing import Dict, List

import jiwer
import librosa
import numpy as np
import torch
import yaml
from tqdm import tqdm
from transformers import Qwen2AudioForConditionalGeneration, Qwen2AudioProcessor

from data_utils import (
    create_l2arctic_data_split, create_vctk_data_split,
    load_splits_from_json, ACCENT_SPEAKERS, VCTK_ACCENT_SPEAKERS,
)
from lora_utils import load_lora_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = "<|audio_bos|><|AUDIO|><|audio_eos|>{user_prompt}"


def normalize_text(text: str) -> str:
    """Normalize text for WER computation (lowercase, strip punctuation, collapse whitespace)."""
    if not text:
        return ""
    import string
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = " ".join(text.split())
    return text


def run_inference(
    model,
    processor: Qwen2AudioProcessor,
    samples: List[Dict],
    user_prompt: str,
    sample_rate: int = 16000,
    max_new_tokens: int = 225,
    batch_size: int = 1,
) -> List[str]:
    """Run greedy inference on a list of samples and return decoded predictions."""
    model.eval()
    predictions = []
    prompt_text = PROMPT_TEMPLATE.format(user_prompt=user_prompt)

    device = next(model.parameters()).device

    for i in tqdm(range(0, len(samples), batch_size), desc="Inference"):
        batch_samples = samples[i : i + batch_size]

        audios = []
        texts = []
        for s in batch_samples:
            audio, _ = librosa.load(s["audio"], sr=sample_rate)
            audios.append(audio)
            texts.append(prompt_text)

        inputs = processor(
            text=texts,
            audio=audios,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
            )

        # Trim prompt tokens from generated output
        input_len = inputs["input_ids"].shape[1]
        generated_ids = generated_ids[:, input_len:]

        decoded = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        predictions.extend(decoded)

    return predictions


def compute_wer(predictions: List[str], references: List[str]) -> Dict:
    """Compute WER and return per-sample + aggregate results."""
    pred_norm = [normalize_text(p) for p in predictions]
    ref_norm = [normalize_text(r) for r in references]

    overall_wer = 100 * jiwer.wer(ref_norm, pred_norm)

    per_sample = []
    for pred, ref, pn, rn in zip(predictions, references, pred_norm, ref_norm):
        sample_wer = 100 * jiwer.wer(rn, pn)
        per_sample.append({
            "prediction": pred,
            "reference": ref,
            "prediction_normalized": pn,
            "reference_normalized": rn,
            "wer": round(sample_wer, 2),
        })

    return {
        "wer": round(overall_wer, 4),
        "num_samples": len(predictions),
        "per_sample": per_sample,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Qwen2-Audio LoRA model")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--accent", required=True)
    parser.add_argument("--adapter_path", default=None, help="Path to LoRA adapter directory")
    parser.add_argument("--baseline", action="store_true", help="Evaluate base model without LoRA")
    parser.add_argument("--output_dir", default=None, help="Where to save results")
    parser.add_argument("--batch_size", type=int, default=1, help="Inference batch size")
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if not args.baseline and not args.adapter_path:
        logger.error("Must specify either --adapter_path or --baseline")
        sys.exit(1)

    # Resolve output dir
    if args.output_dir:
        output_dir = args.output_dir
    elif args.adapter_path:
        output_dir = args.adapter_path
    else:
        output_dir = os.path.join(
            config.get("output", {}).get("base_dir", "../experiment_outcome/finetune"),
            "baseline",
        )
    os.makedirs(output_dir, exist_ok=True)

    # ---- Model ----
    model_cfg = config["model"]
    attn_impl = config.get("reproducibility", {}).get("attn_implementation", "sdpa")

    logger.info(f"Loading base model: {model_cfg['name']}")
    model_load_kwargs = {
        "dtype": getattr(torch, model_cfg.get("dtype", "bfloat16")),
        "attn_implementation": attn_impl,
        "device_map": model_cfg.get("device_map", "cuda:0"),
        "trust_remote_code": True,
        "local_files_only": model_cfg.get("local_files_only", False),
    }
    if model_cfg.get("max_memory"):
        model_load_kwargs["max_memory"] = {
            int(device) if str(device).isdigit() else device: limit
            for device, limit in model_cfg["max_memory"].items()
        }
    base_model = Qwen2AudioForConditionalGeneration.from_pretrained(
        model_cfg["name"], **model_load_kwargs
    )
    processor = Qwen2AudioProcessor.from_pretrained(
        model_cfg["name"],
        trust_remote_code=True,
        local_files_only=model_cfg.get("local_files_only", False),
    )

    if args.adapter_path:
        logger.info(f"Loading LoRA adapter from: {args.adapter_path}")
        model = load_lora_model(base_model, args.adapter_path)
    else:
        model = base_model
        model.eval()

    # ---- Data ----
    data_cfg = config["data"]
    seed = config.get("reproducibility", {}).get("seed", 1234)
    data_seed = config.get("reproducibility", {}).get("data_seed", seed)
    dataset_name = data_cfg.get("dataset", "l2arctic")

    if dataset_name == "vctk":
        vctk_root = data_cfg.get("vctk_root", "../data/vctk")
        split = create_vctk_data_split(
            vctk_root=vctk_root,
            accent=args.accent,
            val_ratio=data_cfg.get("val_ratio", 0.1),
            seed=data_seed,
        )
    else:
        splits_json = data_cfg.get("splits_json", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "l2arctic_finetune_splits.json"))
        if os.path.exists(splits_json):
            split = load_splits_from_json(splits_json, args.accent)
        else:
            split = create_l2arctic_data_split(
                data_dir=data_cfg["data_dir"],
                accent=args.accent,
                val_ratio=data_cfg.get("val_ratio", 0.1),
                seed=data_seed,
            )
    test_samples = split["test"]
    if args.max_samples is not None:
        test_samples = test_samples[:args.max_samples]
    logger.info(f"Test set: {len(test_samples)} samples (test_speakers: {split['split_info'].get('test_speakers', split['split_info'].get('test_speaker', 'N/A'))})")

    # ---- Inference ----
    user_prompt = config.get("prompt", {}).get(
        "user_template", "Identify the words spoken by the speaker and transcribe:"
    )

    predictions = run_inference(
        model=model,
        processor=processor,
        samples=test_samples,
        user_prompt=user_prompt,
        sample_rate=data_cfg.get("sample_rate", 16000),
        max_new_tokens=(
            args.max_new_tokens
            if args.max_new_tokens is not None
            else config.get("training", {}).get("generation_max_length", 50)
        ),
        batch_size=args.batch_size,
    )

    references = [s["text"] for s in test_samples]

    # ---- Compute WER ----
    results = compute_wer(predictions, references)
    results["accent"] = args.accent
    results["adapter_path"] = args.adapter_path
    results["is_baseline"] = args.baseline

    mode = "baseline" if args.baseline else "finetuned"
    accent_label = args.accent.replace("/", "__")
    result_file = os.path.join(output_dir, f"eval_{accent_label}_{mode}.json")
    with open(result_file, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info(f"[{args.accent}] WER = {results['wer']:.2f}% ({mode})")
    logger.info(f"Results saved to {result_file}")


if __name__ == "__main__":
    main()
