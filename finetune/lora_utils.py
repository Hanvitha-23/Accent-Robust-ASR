"""
LoRA utilities for Qwen2-Audio finetuning.
Wraps PEFT LoraConfig with layer-range control for audio_tower encoder.
"""

import logging
from typing import Dict, List, Optional

import torch
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
from transformers import Qwen2AudioForConditionalGeneration

logger = logging.getLogger(__name__)


def _build_audio_tower_target_regex(
    proj_names: List[str],
    layer_indices: Optional[List[int]] = None,
) -> str:
    """
    Build a regex that matches ONLY audio_tower encoder attention projections.

    PEFT's layers_to_transform matches layer indices globally (audio_tower AND
    language_model both have numbered layers with q_proj/v_proj). Using a regex
    target_modules pattern avoids this ambiguity entirely.

    Examples:
        proj_names=["q_proj","v_proj"], layer_indices=None
          -> "audio_tower\\.layers\\.\\d+\\.self_attn\\.(q_proj|v_proj)"
        proj_names=["q_proj","v_proj"], layer_indices=[27,28,29,30,31]
          -> "audio_tower\\.layers\\.(27|28|29|30|31)\\.self_attn\\.(q_proj|v_proj)"
    """
    proj_pattern = "|".join(proj_names)
    if layer_indices is None:
        layer_pattern = r"\d+"
    else:
        layer_pattern = "|".join(str(i) for i in layer_indices)
    return rf"audio_tower\.layers\.({layer_pattern})\.self_attn\.({proj_pattern})"


def create_lora_config(
    target_modules: List[str],
    layers_to_transform: Optional[List[int]] = None,
    rank: int = 16,
    alpha: int = 16,
    dropout: float = 0.05,
    layer_groups: Optional[List[Dict]] = None,
) -> LoraConfig:
    """
    Create a LoRA config targeting audio_tower encoder attention layers.

    Uses a regex target_modules pattern to ensure ONLY audio_tower layers are
    adapted (not language_model layers which also contain q_proj/v_proj).

    Args:
        target_modules: Projection names to adapt, e.g. ["q_proj", "v_proj"].
        layers_to_transform: Which encoder layer indices to apply LoRA to.
            None means all 32 layers. E.g. [27,28,29,30,31] for last-5.
        rank: LoRA rank (ignored when layer_groups is provided).
        alpha: LoRA alpha (ignored when layer_groups is provided).
        dropout: LoRA dropout rate.
        layer_groups: Per-group rank/alpha specification. Each entry is a dict
            with keys "layers" (list of ints), "rank" (int), "alpha" (int).
            When provided, layers_to_transform/rank/alpha are ignored.
    """
    if layer_groups:
        all_layers = []
        for g in layer_groups:
            all_layers.extend(g["layers"])
        target_regex = _build_audio_tower_target_regex(target_modules, sorted(all_layers))

        # Use the smallest rank as default; override others via patterns
        default_rank = min(g["rank"] for g in layer_groups)
        default_alpha = min(g["alpha"] for g in layer_groups)

        rank_pattern: Dict[str, int] = {}
        alpha_pattern: Dict[str, int] = {}
        for g in layer_groups:
            if g["rank"] == default_rank and g["alpha"] == default_alpha:
                continue
            for layer_idx in g["layers"]:
                for proj in target_modules:
                    key = f"audio_tower.layers.{layer_idx}.self_attn.{proj}"
                    rank_pattern[key] = g["rank"]
                    alpha_pattern[key] = g["alpha"]

        config = LoraConfig(
            r=default_rank,
            lora_alpha=default_alpha,
            lora_dropout=dropout,
            target_modules=target_regex,
            rank_pattern=rank_pattern,
            alpha_pattern=alpha_pattern,
            modules_to_save=None,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )

        group_desc = ", ".join(
            f"L{g['layers'][0]}-{g['layers'][-1]}:r={g['rank']}" for g in layer_groups
        )
        total_params = sum(
            len(g["layers"]) * len(target_modules) * 2 * 1280 * g["rank"]
            for g in layer_groups
        )
        logger.info(
            f"LoRA config (layer-weighted): [{group_desc}], dropout={dropout}, "
            f"targets={target_modules}"
        )
        logger.info(f"Estimated trainable params: {total_params:,}")
        logger.info(f"Target regex: {target_regex}")
        return config

    # --- Uniform rank path (original behavior) ---
    target_regex = _build_audio_tower_target_regex(target_modules, layers_to_transform)

    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_regex,
        modules_to_save=None,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    layer_desc = f"layers {layers_to_transform}" if layers_to_transform else "all 32 layers"
    logger.info(
        f"LoRA config: rank={rank}, alpha={alpha}, dropout={dropout}, "
        f"targets={target_modules}, {layer_desc}"
    )
    logger.info(f"Target regex: {target_regex}")
    return config


def apply_lora(
    model: Qwen2AudioForConditionalGeneration,
    lora_config: LoraConfig,
) -> PeftModel:
    """
    Apply LoRA adapters to the model and freeze all non-LoRA parameters.

    The base model is fully frozen; only LoRA adapter weights are trainable.
    """
    # Freeze entire base model first
    for param in model.parameters():
        param.requires_grad = False

    peft_model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())
    logger.info(
        f"LoRA applied: {trainable:,} trainable / {total:,} total "
        f"({trainable / total * 100:.2f}%)"
    )

    return peft_model


def load_lora_model(
    base_model: Qwen2AudioForConditionalGeneration,
    adapter_path: str,
) -> PeftModel:
    """Load a saved LoRA adapter onto a base model for inference."""
    peft_model = PeftModel.from_pretrained(base_model, adapter_path)
    peft_model.eval()
    logger.info(f"Loaded LoRA adapter from {adapter_path}")
    return peft_model


def print_trainable_parameters(model):
    """Print a summary of trainable vs total parameters."""
    trainable = 0
    total = 0
    for name, param in model.named_parameters():
        total += param.numel()
        if param.requires_grad:
            trainable += param.numel()
            logger.debug(f"  trainable: {name} [{param.shape}]")

    logger.info(
        f"Parameters: {trainable:,} trainable / {total:,} total "
        f"({trainable / total * 100:.4f}%)"
    )
    return trainable, total
