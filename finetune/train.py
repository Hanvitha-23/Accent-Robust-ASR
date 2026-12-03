"""
Unified training entry point for Qwen2-Audio LoRA finetuning.

Usage:
    python train.py --config config/l2arctic_config.yaml --accent arabic
"""

import argparse
import logging
import os
import random
import sys
from dataclasses import dataclass
from typing import Any, Dict, List

import librosa
import numpy as np
import torch
import yaml
from transformers import (
    Qwen2AudioForConditionalGeneration,
    Qwen2AudioProcessor,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from data_utils import prepare_datasets
from lora_utils import apply_lora, create_lora_config, print_trainable_parameters

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_global_seed(seed: int = 1234):
    """Lock all sources of randomness for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    # torch.use_deterministic_algorithms requires CUBLAS_WORKSPACE_CONFIG
    # to be set in the environment (done in slurm script).
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        torch.use_deterministic_algorithms(True, warn_only=True)
        logger.info("Deterministic algorithms enabled (warn_only=True)")
    logger.info(f"Global seed set to {seed}")


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(path: str) -> Dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Data collator
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = "<|audio_bos|><|AUDIO|><|audio_eos|>{user_prompt}"


@dataclass
class Qwen2AudioSeq2SeqCollator:
    """
    Data collator for Qwen2-Audio ASR finetuning.

    Qwen2-Audio is a decoder-only multimodal LLM. Audio tokens and text tokens
    are concatenated into a single sequence:

        [BOS] [audio_tokens...] [prompt_text_tokens] [transcript_tokens] [PAD...]

    Its forward() computes loss using:
        shift_labels = labels[..., 1:][attention_mask[..., 1:] != 0]
    which requires labels to have the same seq_len as input_ids.

    Strategy: pass "prompt + transcript" as the text input so that input_ids
    contains the full sequence. Then build labels = input_ids with the prompt
    portion (everything before transcript) masked to -100.

    Per-sample transcript token count is computed with the tokenizer
    (add_special_tokens=False) to precisely locate the boundary.
    """
    processor: Qwen2AudioProcessor
    user_prompt: str = "Identify the words spoken by the speaker and transcribe:"
    max_label_length: int = 448
    sample_rate: int = 16000

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        prompt_text = PROMPT_TEMPLATE.format(user_prompt=self.user_prompt)
        tokenizer = self.processor.tokenizer

        audios = []
        full_texts = []
        transcript_token_lens = []

        for feat in features:
            audio_array, _ = librosa.load(feat["audio"], sr=self.sample_rate)
            audios.append(audio_array)
            # A leading space makes the transcript a tokenization-stable suffix.
            # Without it, BPE can merge the prompt's trailing colon with the
            # first transcript token, causing the colon to leak into labels.
            transcript_text = " " + feat["text"]
            full_texts.append(prompt_text + transcript_text)
            n_toks = len(
                tokenizer(transcript_text, add_special_tokens=False)["input_ids"]
            )
            transcript_token_lens.append(n_toks)

        batch = self.processor(
            text=full_texts,
            audio=audios,
            sampling_rate=self.processor.feature_extractor.sampling_rate,
            return_tensors="pt",
            padding=True,
        )

        input_ids = batch["input_ids"]  # [B, seq_len]
        seq_len = input_ids.shape[1]
        labels = torch.full_like(input_ids, -100)

        # Left-padded by Qwen2AudioProcessor: transcript is always at the
        # rightmost positions of each sequence, so we copy the last
        # n_transcript tokens from input_ids into labels.
        for i, n_transcript in enumerate(transcript_token_lens):
            if n_transcript > 0:
                labels[i, seq_len - n_transcript :] = input_ids[i, seq_len - n_transcript :]

        batch["labels"] = labels

        return batch


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Qwen2-Audio LoRA finetuning")
    parser.add_argument("--config", required=True, help="Config YAML path")
    parser.add_argument("--accent", required=True,
                        help="Target accent to finetune on (or splits key for custom splits)")
    parser.add_argument("--output_dir", default=None, help="Override output directory")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    # Resolve output directory
    exp_name = config.get("experiment", {}).get("name", "default")
    output_dir = args.output_dir or os.path.join(
        config.get("output", {}).get("base_dir", "../experiment_outcome/finetune"),
        exp_name,
        args.accent,
    )
    os.makedirs(output_dir, exist_ok=True)

    # Setup file logging
    file_handler = logging.FileHandler(os.path.join(output_dir, "train.log"))
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logging.getLogger().addHandler(file_handler)

    logger.info(f"Experiment: {exp_name} | Accent: {args.accent}")
    logger.info(f"Output dir: {output_dir}")

    # Save full resolved config
    with open(os.path.join(output_dir, "config_resolved.yaml"), "w") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    # ---- Reproducibility ----
    seed = config.get("reproducibility", {}).get("seed", 1234)
    set_global_seed(seed)

    # ---- Model ----
    model_cfg = config["model"]
    logger.info(f"Loading model: {model_cfg['name']}")

    attn_impl = config.get("reproducibility", {}).get("attn_implementation", "sdpa")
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
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        model_cfg["name"], **model_load_kwargs
    )
    processor = Qwen2AudioProcessor.from_pretrained(
        model_cfg["name"],
        trust_remote_code=True,
        local_files_only=model_cfg.get("local_files_only", False),
    )

    # Ensure pad token is set
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # ---- LoRA ----
    lora_cfg = config["lora"]
    layers_to_transform = lora_cfg.get("layers_to_transform", None)

    # Expand rank_gradient shorthand into layer_groups
    layer_groups = lora_cfg.get("layer_groups")
    gradient_cfg = lora_cfg.get("rank_gradient")
    if gradient_cfg and not layer_groups:
        n = gradient_cfg["num_layers"]
        r_min = gradient_cfg["min_rank"]
        r_max = gradient_cfg["max_rank"]
        start_layer = gradient_cfg.get("start_layer", 0)
        layer_groups = []
        for i in range(n):
            r = round(r_min + (r_max - r_min) * i / (n - 1)) if n > 1 else r_min
            layer_groups.append({"layers": [start_layer + i], "rank": r, "alpha": r})

    lora_config = create_lora_config(
        target_modules=lora_cfg["target_modules"],
        layers_to_transform=layers_to_transform,
        rank=lora_cfg.get("rank", 16),
        alpha=lora_cfg.get("alpha", 16),
        dropout=lora_cfg.get("dropout", 0.05),
        layer_groups=layer_groups,
    )

    # Reset seed before LoRA init for identical initialization across experiments
    set_global_seed(seed)
    model = apply_lora(model, lora_config)
    print_trainable_parameters(model)

    # Required for gradient checkpointing with frozen base + LoRA:
    # ensures intermediate tensors retain requires_grad so that
    # checkpointed recomputation can propagate gradients through audio_tower.
    model.enable_input_require_grads()

    gradient_checkpointing = config["training"].get("gradient_checkpointing", False)
    if gradient_checkpointing:
        model.config.use_cache = False

    # ---- Data ----
    data_cfg = config["data"]
    data_seed = config.get("reproducibility", {}).get("data_seed", seed)

    dataset = prepare_datasets(
        accent=args.accent,
        output_dir=output_dir,
        data_cfg=data_cfg,
        seed=data_seed,
        val_ratio=data_cfg.get("val_ratio", 0.1),
    )

    logger.info(f"Dataset loaded: {dataset}")

    data_collator = Qwen2AudioSeq2SeqCollator(
        processor=processor,
        user_prompt=config.get("prompt", {}).get(
            "user_template", "Identify the words spoken by the speaker and transcribe:"
        ),
        max_label_length=config["training"].get("max_label_length", 448),
        sample_rate=data_cfg.get("sample_rate", 16000),
    )

    # ---- Training arguments ----
    train_cfg = config["training"]
    data_seed = config.get("reproducibility", {}).get("data_seed", seed)

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_cfg.get("num_epochs", 3),
        per_device_train_batch_size=train_cfg.get("per_device_batch_size", 4),
        per_device_eval_batch_size=train_cfg.get("per_device_batch_size", 4),
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 4),
        learning_rate=train_cfg.get("learning_rate", 5e-5),
        lr_scheduler_type=train_cfg.get("lr_scheduler", "linear"),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.05),
        bf16=train_cfg.get("bf16", False),
        fp16=train_cfg.get("fp16", False),
        gradient_checkpointing=gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_steps=train_cfg.get("max_steps", -1),
        eval_strategy=train_cfg.get("eval_strategy", "epoch"),
        save_strategy=train_cfg.get("save_strategy", "epoch"),
        save_total_limit=2,
        load_best_model_at_end=train_cfg.get("load_best_model_at_end", True),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        # predict_with_generate is disabled: Qwen2-Audio is decoder-only, so
        # training input_ids contain the transcript and cannot be reused for
        # generation.  WER evaluation is done post-training via evaluate.py.
        predict_with_generate=False,
        logging_steps=train_cfg.get("logging_steps", 10),
        report_to=train_cfg.get("report_to", ["tensorboard"]),
        push_to_hub=False,
        seed=seed,
        data_seed=data_seed,
        dataloader_num_workers=train_cfg.get("num_workers", 4),
        remove_unused_columns=False,
    )

    # ---- Trainer ----
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        tokenizer=processor.feature_extractor,
    )

    # ---- Train ----
    logger.info("Starting training...")
    torch.cuda.empty_cache()
    train_result = trainer.train()

    if torch.cuda.is_available():
        for device_idx in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device_idx)
            peak_allocated = torch.cuda.max_memory_allocated(device_idx) / (1024 ** 3)
            peak_reserved = torch.cuda.max_memory_reserved(device_idx) / (1024 ** 3)
            logger.info(
                f"GPU {device_idx} peak memory: {peak_allocated:.2f} GiB allocated, "
                f"{peak_reserved:.2f} GiB reserved"
            )

    # ---- Save ----
    logger.info(f"Saving adapter to {output_dir}")
    trainer.save_model(output_dir)

    # Save training metrics
    metrics = train_result.metrics
    metrics["train_samples"] = len(dataset["train"])
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    # ---- Eval on validation set ----
    val_metrics = {}
    if train_cfg.get("run_final_eval", True):
        logger.info("Evaluating on validation set...")
        val_metrics = trainer.evaluate(dataset["validation"], metric_key_prefix="val")
        trainer.log_metrics("val", val_metrics)
        trainer.save_metrics("val", val_metrics)

    logger.info("Training complete.")
    logger.info(f"Best model saved to: {output_dir}")
    logger.info(f"Final val loss: {val_metrics.get('val_loss', 'not run')}")
    logger.info("Run evaluate.py for WER computation.")


if __name__ == "__main__":
    main()
