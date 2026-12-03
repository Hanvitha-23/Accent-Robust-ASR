"""
Evaluate finetune adapter (or baseline) on the EXACT same test samples
that steering evaluated on.

Reads the selected test items directly from steering's results.json
(baseline_details field), which contains the balanced-sampled subset
with WER=0 and WER>0 items.

Usage:
    python evaluate_on_steering_tests.py \
        --config config/vctk_config.yaml \
        --accent scottish \
        --adapter_path ../experiment_outcome/finetune_vctk/vctk_strict_aligned/scottish \
        --steering_results ../experiment_outcome/leaveout_vctk/single_sweep/scottish/leave_both/results.json \
        --output_dir ../experiment_outcome/finetune_vctk/eval_on_steering/vctk_strict_aligned
"""

import argparse
import json
import logging
import os
import sys

import torch
import yaml
from transformers import Qwen2AudioForConditionalGeneration, Qwen2AudioProcessor

from evaluate import run_inference, compute_wer
from lora_utils import load_lora_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def load_steering_exact_test_items(results_json: str):
    """Load the exact test items from a steering results.json file."""
    with open(results_json) as f:
        data = json.load(f)

    items = data["baseline_details"]
    condition = data["metadata"]["condition"]

    samples = [
        {"audio": it["audio_path"], "text": it["reference"],
         "speaker_id": it.get("speaker_id", ""),
         "sentence_id": it.get("sentence_id", ""),
         "steering_baseline_wer": it["wer"]}
        for it in items
    ]

    n_wer0 = sum(1 for it in items if it["wer"] == 0.0)
    n_wer_pos = len(items) - n_wer0
    logger.info(f"Loaded {len(samples)} exact steering test items "
                f"(wer0={n_wer0}, wer>0={n_wer_pos}, condition={condition})")
    return samples, data["metadata"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--accent", required=True)
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--steering_results", nargs="+", required=True,
                        help="One or more steering results.json files")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if not args.baseline and not args.adapter_path:
        logger.error("Must specify --adapter_path or --baseline")
        sys.exit(1)

    model_cfg = config["model"]
    attn_impl = config.get("reproducibility", {}).get("attn_implementation", "sdpa")
    logger.info(f"Loading base model: {model_cfg['name']}")
    base_model = Qwen2AudioForConditionalGeneration.from_pretrained(
        model_cfg["name"],
        dtype=getattr(torch, model_cfg.get("dtype", "bfloat16")),
        attn_implementation=attn_impl,
        device_map=model_cfg.get("device_map", "cuda:0"),
        trust_remote_code=True,
    )
    processor = Qwen2AudioProcessor.from_pretrained(model_cfg["name"], trust_remote_code=True)

    if args.adapter_path:
        logger.info(f"Loading LoRA adapter: {args.adapter_path}")
        model = load_lora_model(base_model, args.adapter_path)
    else:
        model = base_model
        model.eval()

    user_prompt = config.get("prompt", {}).get(
        "user_template", "Identify the words spoken by the speaker and transcribe:")
    sample_rate = config.get("data", {}).get("sample_rate", 16000)
    max_new_tokens = config.get("training", {}).get("generation_max_length", 225)
    mode = "baseline" if args.baseline else "finetuned"

    os.makedirs(args.output_dir, exist_ok=True)
    summary = {}

    for results_path in args.steering_results:
        samples, steer_meta = load_steering_exact_test_items(results_path)
        condition = steer_meta["condition"]
        # Derive a label from the path for folds etc.
        label = os.path.basename(os.path.dirname(results_path))

        logger.info(f"[{args.accent}/{label}] Evaluating {mode} on {len(samples)} exact steering test items...")

        predictions = run_inference(
            model=model, processor=processor, samples=samples,
            user_prompt=user_prompt, sample_rate=sample_rate,
            max_new_tokens=max_new_tokens, batch_size=args.batch_size,
        )

        references = [s["text"] for s in samples]
        results = compute_wer(predictions, references)
        results["accent"] = args.accent
        results["condition"] = condition
        results["condition_label"] = label
        results["mode"] = mode
        results["adapter_path"] = args.adapter_path
        results["steering_meta"] = steer_meta

        out_file = os.path.join(args.output_dir, f"eval_{args.accent}_{label}_{mode}.json")
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logger.info(f"[{args.accent}/{label}] WER = {results['wer']:.2f}% ({mode}, n={results['num_samples']})")
        summary[label] = {"wer": results["wer"], "num_samples": results["num_samples"]}

    summary_file = os.path.join(args.output_dir, f"summary_{args.accent}_{mode}.json")
    with open(summary_file, "w") as f:
        json.dump({"accent": args.accent, "mode": mode, "conditions": summary}, f, indent=2)
    logger.info(f"Summary saved to {summary_file}")


if __name__ == "__main__":
    main()
