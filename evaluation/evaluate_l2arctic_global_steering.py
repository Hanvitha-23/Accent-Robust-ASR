#!/usr/bin/env python3
"""Paired, resumable evaluation of L2-ARCTIC global activation steering.

The evaluator reuses the frozen unsteered predictions instead of regenerating
them, reproduces the repository's seed-1234 balanced sampling per fold, and
evaluates every selected utterance (including baseline-WER-zero examples).
It reports both macro utterance WER and corpus WER, which the paper does not
clearly distinguish.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

from evaluate_l2arctic_baseline import DEFAULT_PROMPT, utterance_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = (
    PROJECT_ROOT
    / ".cache/huggingface/models--Qwen--Qwen2-Audio-7B/snapshots/"
    "dd84470756e6277a71d4d7188773a43cde92696e"
)
DEFAULT_SPLITS = PROJECT_ROOT / "experiment_outcome/steering_l2arctic/splits.json"
DEFAULT_BASELINE = (
    PROJECT_ROOT / "experiment_outcome/baseline_l2arctic/full/predictions.jsonl"
)
DEFAULT_VECTORS = PROJECT_ROOT / "experiment_outcome/global_steering_l2arctic"
DEFAULT_OUTPUT = DEFAULT_VECTORS / "balanced_pilot_l15_l19"
LOGGER = logging.getLogger("global_steering_eval")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--vectors-base", type=Path, default=DEFAULT_VECTORS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--accents", default="arabic,hindi,spanish")
    parser.add_argument(
        "--folds", default="1,2,3,4", help="Comma-separated leave-both fold numbers"
    )
    parser.add_argument("--layers", default="15,16,17,18,19")
    parser.add_argument("--alphas", default="0.5,1,2,5")
    parser.add_argument("--target-per-fold", type=int, default=50)
    parser.add_argument(
        "--selection-mode",
        choices=("balanced", "all_test"),
        default="balanced",
        help="Use the paper-style balanced subset or every frozen test row.",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--max-memory-per-gpu", default="9GiB")
    parser.add_argument("--cpu-memory", default="64GiB")
    parser.add_argument("--bootstrap-samples", type=int, default=2_000)
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, path)


def parse_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_floats(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def stratified_positive_sample(
    rows: list[dict[str, Any]], count: int, rng: random.Random
) -> list[dict[str, Any]]:
    if len(rows) <= count:
        return list(rows)
    bins: dict[str, list[dict[str, Any]]] = {"low": [], "mid": [], "high": []}
    for row in rows:
        if row["wer"] <= 0.33:
            bins["low"].append(row)
        elif row["wer"] <= 0.66:
            bins["mid"].append(row)
        else:
            bins["high"].append(row)
    selected: list[dict[str, Any]] = []
    remaining = count
    for name in ("low", "mid", "high"):
        pool = bins[name]
        if not pool:
            continue
        quota = max(1, round(count * len(pool) / len(rows)))
        quota = min(quota, len(pool), remaining)
        selected.extend(rng.sample(pool, quota))
        remaining -= quota
    if remaining:
        selected_ids = {id(row) for row in selected}
        leftover = [row for row in rows if id(row) not in selected_ids]
        selected.extend(rng.sample(leftover, min(remaining, len(leftover))))
    return selected[:count]


def freeze_selection(
    args: argparse.Namespace,
    splits: dict[str, Any],
    baseline_rows: list[dict[str, Any]],
    accents: list[str],
    folds: list[int],
) -> dict[tuple[str, int], list[dict[str, Any]]]:
    baseline_by_path = {row["audio_path"]: row for row in baseline_rows}
    selected: dict[tuple[str, int], list[dict[str, Any]]] = {}
    selection_root = args.output_dir / "selections"
    for accent in accents:
        for fold in folds:
            split_name = f"leave_both_fold{fold}"
            items = splits[accent][split_name]["test_items"]
            try:
                pool = [baseline_by_path[item["audio_path"]] for item in items]
            except KeyError as exc:
                raise KeyError(f"Frozen baseline lacks test path {exc.args[0]}") from exc
            if len({row["audio_path"] for row in pool}) != len(pool):
                raise ValueError(f"Duplicate test audio in {accent}/{split_name}")

            zeros = [row for row in pool if row["wer"] == 0.0]
            positives = [row for row in pool if row["wer"] > 0.0]
            if args.selection_mode == "all_test":
                chosen_zero = zeros
                chosen_positive = positives
                sampling = "all_frozen_test_rows"
            else:
                half = args.target_per_fold // 2
                n_positive = min(half, len(positives))
                n_zero = min(half, len(zeros))
                if n_positive < half:
                    n_zero = min(args.target_per_fold - n_positive, len(zeros))
                elif n_zero < half:
                    n_positive = min(args.target_per_fold - n_zero, len(positives))

                # Match the upstream evaluator: a fresh seed per fold, positives first.
                rng = random.Random(args.seed)
                chosen_positive = stratified_positive_sample(positives, n_positive, rng)
                chosen_zero = rng.sample(zeros, n_zero) if n_zero < len(zeros) else zeros
                sampling = "upstream_seed1234_stratified_positive_v1"
            chosen = []
            for stratum, rows in (("wer_zero", chosen_zero), ("wer_positive", chosen_positive)):
                for row in rows:
                    chosen.append(
                        {
                            "key": row["key"],
                            "accent": accent,
                            "fold": split_name,
                            "speaker_id": row["speaker_id"],
                            "sentence_id": row["sentence_id"],
                            "audio_path": row["audio_path"],
                            "reference": row["reference"],
                            "baseline_hypothesis": row["hypothesis"],
                            "baseline_wer": row["wer"],
                            "baseline_word_hits": row["word_hits"],
                            "baseline_word_substitutions": row["word_substitutions"],
                            "baseline_word_deletions": row["word_deletions"],
                            "baseline_word_insertions": row["word_insertions"],
                            "reference_words": row["reference_words"],
                            "audio_seconds": row["audio_seconds"],
                            "stratum": stratum,
                        }
                    )
            if args.selection_mode == "balanced" and len(chosen) != args.target_per_fold:
                raise ValueError(
                    f"Selected {len(chosen)} rather than {args.target_per_fold} for "
                    f"{accent}/{split_name}"
                )
            selection_path = selection_root / accent / f"{split_name}.json"
            payload = {
                "metadata": {
                    "accent": accent,
                    "fold": split_name,
                    "seed": args.seed,
                    "target": len(chosen),
                    "baseline_pool": len(pool),
                    "pool_wer_zero": len(zeros),
                    "pool_wer_positive": len(positives),
                    "selected_wer_zero": len(chosen_zero),
                    "selected_wer_positive": len(chosen_positive),
                    "sampling": sampling,
                },
                "rows": chosen,
            }
            if selection_path.exists():
                previous = json.loads(selection_path.read_text())
                if previous != payload:
                    raise ValueError(f"Frozen selection changed: {selection_path}")
            else:
                atomic_json(selection_path, payload)
            selected[(accent, fold)] = chosen
            LOGGER.info(
                "%s/%s: pool=%d, selected=%d (%d zero + %d positive)",
                accent,
                split_name,
                len(pool),
                len(chosen),
                len(chosen_zero),
                len(chosen_positive),
            )
    return selected


def load_model(args: argparse.Namespace):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    maximum: dict[int | str, str] = {
        index: args.max_memory_per_gpu for index in range(torch.cuda.device_count())
    }
    maximum["cpu"] = args.cpu_memory
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.float16,
        device_map="auto",
        max_memory=maximum,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).eval()
    LOGGER.info("Device map: %s", model.hf_device_map)
    return model, processor


def load_audio(path: str, sample_rate: int) -> np.ndarray:
    audio, source_rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1, dtype=np.float32)
    if source_rate != sample_rate:
        audio = soxr.resample(audio, source_rate, sample_rate, quality="HQ")
    return np.asarray(audio, dtype=np.float32)


def generate_batch(
    batch: list[dict[str, Any]], model, processor, args: argparse.Namespace
) -> list[dict[str, Any]]:
    audios = [load_audio(row["audio_path"], args.sample_rate) for row in batch]
    inputs = processor(
        text=[DEFAULT_PROMPT] * len(batch),
        audio=audios,
        sampling_rate=args.sample_rate,
        return_tensors="pt",
        padding=True,
    ).to(model.device)
    input_length = inputs.input_ids.shape[1]
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            num_beams=1,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    hypotheses = processor.batch_decode(
        generated[:, input_length:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    results = []
    for row, hypothesis in zip(batch, hypotheses):
        hypothesis = hypothesis.strip()
        generated_tokens = len(
            processor.tokenizer(hypothesis, add_special_tokens=False).input_ids
        )
        metrics = utterance_metrics(row["reference"], hypothesis)
        results.append(
            {
                "key": row["key"],
                "accent": row["accent"],
                "fold": row["fold"],
                "speaker_id": row["speaker_id"],
                "sentence_id": row["sentence_id"],
                "audio_path": row["audio_path"],
                "reference": row["reference"],
                "baseline_hypothesis": row["baseline_hypothesis"],
                "baseline_wer": row["baseline_wer"],
                "steered_hypothesis": hypothesis,
                "steered_wer": metrics["wer"],
                "delta_wer": metrics["wer"] - row["baseline_wer"],
                "steered_word_hits": metrics["word_hits"],
                "steered_word_substitutions": metrics["word_substitutions"],
                "steered_word_deletions": metrics["word_deletions"],
                "steered_word_insertions": metrics["word_insertions"],
                "reference_words": metrics["reference_words"],
                "steered_exact_match": metrics["exact_match"],
                "generated_tokens": generated_tokens,
                "hit_generation_cap": generated_tokens >= args.max_new_tokens - 1,
                "batch_size": len(batch),
                "batch_generation_seconds": round(elapsed, 6),
                "generated_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
    return results


def alpha_slug(alpha: float) -> str:
    return format(alpha, "g").replace("-", "neg").replace(".", "p")


def combo_path(output: Path, accent: str, fold: int, layer: int, alpha: float) -> Path:
    return (
        output
        / "predictions"
        / accent
        / f"leave_both_fold{fold}"
        / f"layer_{layer:02d}_alpha_{alpha_slug(alpha)}.jsonl"
    )


def vector_path(base: Path, accent: str, fold: int, layer: int) -> Path:
    return (
        base
        / accent
        / f"leave_both_fold{fold}"
        / "mean_shift_vectors"
        / f"audio_tower_layers_{layer}.npy"
    )


def run_combo(
    rows: list[dict[str, Any]],
    model,
    processor,
    args: argparse.Namespace,
    accent: str,
    fold: int,
    layer: int,
    alpha: float,
) -> None:
    output_path = combo_path(args.output_dir, accent, fold, layer, alpha)
    existing = read_jsonl(output_path)
    existing_by_key = {row["key"]: row for row in existing}
    if len(existing_by_key) != len(existing):
        raise ValueError(f"Duplicate rows in {output_path}")
    pending = [row for row in rows if row["key"] not in existing_by_key]
    if not pending:
        LOGGER.info("[skip] %s fold%d L%d a=%s", accent, fold, layer, alpha)
        return

    path = vector_path(args.vectors_base, accent, fold, layer)
    direction_array = np.load(path)
    if direction_array.shape != (1280,) or not np.isfinite(direction_array).all():
        raise ValueError(f"Invalid steering vector: {path}")
    direction = torch.from_numpy(direction_array).float()
    direction = direction / direction.norm().clamp(min=1e-8)
    module = model.audio_tower.layers[layer]
    direction = direction.to(module.self_attn.q_proj.weight.device)

    def steering_hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        patched = (hidden.float() + alpha * direction).to(hidden.dtype)
        if isinstance(output, tuple):
            return (patched,) + output[1:]
        return patched

    output_path.parent.mkdir(parents=True, exist_ok=True)
    handle = module.register_forward_hook(steering_hook)
    try:
        with output_path.open("a", encoding="utf-8") as output_handle:
            for start in tqdm(
                range(0, len(pending), args.batch_size),
                desc=f"{accent} f{fold} L{layer} a={alpha:g}",
                leave=False,
            ):
                batch_rows = generate_batch(
                    pending[start : start + args.batch_size], model, processor, args
                )
                for result in batch_rows:
                    result["layer"] = layer
                    result["alpha"] = alpha
                    result["direction_norm_before_normalization"] = float(
                        np.linalg.norm(direction_array)
                    )
                    output_handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    output_handle.flush()
    finally:
        handle.remove()


def paired_summary(
    selected: list[dict[str, Any]],
    results: list[dict[str, Any]],
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    result_by_key = {row["key"]: row for row in results}
    paired = [(row, result_by_key[row["key"]]) for row in selected if row["key"] in result_by_key]
    if not paired:
        return {"n": 0, "complete": False}
    baseline_macro = np.asarray([base["baseline_wer"] for base, _ in paired])
    steered_macro = np.asarray([result["steered_wer"] for _, result in paired])
    baseline_errors = np.asarray(
        [
            base["baseline_word_substitutions"]
            + base["baseline_word_deletions"]
            + base["baseline_word_insertions"]
            for base, _ in paired
        ],
        dtype=np.float64,
    )
    steered_errors = np.asarray(
        [
            result["steered_word_substitutions"]
            + result["steered_word_deletions"]
            + result["steered_word_insertions"]
            for _, result in paired
        ],
        dtype=np.float64,
    )
    denominators = np.asarray([base["reference_words"] for base, _ in paired], dtype=np.float64)
    deltas = steered_macro - baseline_macro
    macro_ci = None
    corpus_ci = None
    if bootstrap_samples > 0 and len(paired) > 1:
        rng = np.random.default_rng(seed)
        macro_draws = np.empty(bootstrap_samples)
        corpus_draws = np.empty(bootstrap_samples)
        for index in range(bootstrap_samples):
            chosen = rng.integers(0, len(paired), len(paired))
            macro_draws[index] = deltas[chosen].mean()
            corpus_draws[index] = (
                (steered_errors[chosen].sum() - baseline_errors[chosen].sum())
                / denominators[chosen].sum()
            )
        macro_ci = [float(x) for x in np.percentile(macro_draws, [2.5, 97.5])]
        corpus_ci = [float(x) for x in np.percentile(corpus_draws, [2.5, 97.5])]
    denominator = denominators.sum()
    return {
        "n": len(paired),
        "complete": len(paired) == len(selected),
        "baseline_macro_utterance_wer": float(baseline_macro.mean()),
        "steered_macro_utterance_wer": float(steered_macro.mean()),
        "delta_macro_utterance_wer": float(deltas.mean()),
        "delta_macro_utterance_wer_bootstrap_95_ci": macro_ci,
        "baseline_corpus_wer": float(baseline_errors.sum() / denominator),
        "steered_corpus_wer": float(steered_errors.sum() / denominator),
        "delta_corpus_wer": float(
            (steered_errors.sum() - baseline_errors.sum()) / denominator
        ),
        "delta_corpus_wer_bootstrap_95_ci": corpus_ci,
        "improved": int((deltas < 0).sum()),
        "degraded": int((deltas > 0).sum()),
        "unchanged": int((deltas == 0).sum()),
        "baseline_exact": int((baseline_macro == 0).sum()),
        "steered_exact": sum(result["steered_exact_match"] for _, result in paired),
    }


def stable_seed(parts: tuple[Any, ...], base_seed: int) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return base_seed + int.from_bytes(digest[:4], "little")


def write_summary(
    args: argparse.Namespace,
    selected: dict[tuple[str, int], list[dict[str, Any]]],
    accents: list[str],
    folds: list[int],
    layers: list[int],
    alphas: list[float],
) -> dict[str, Any]:
    fold_summaries = []
    for accent in accents:
        for fold in folds:
            for layer in layers:
                for alpha in alphas:
                    results = read_jsonl(combo_path(args.output_dir, accent, fold, layer, alpha))
                    metrics = paired_summary(
                        selected[(accent, fold)],
                        results,
                        stable_seed((accent, fold, layer, alpha), args.seed),
                        args.bootstrap_samples,
                    )
                    fold_summaries.append(
                        {
                            "accent": accent,
                            "fold": f"leave_both_fold{fold}",
                            "layer": layer,
                            "alpha": alpha,
                            **metrics,
                        }
                    )

    accent_summaries = []
    for accent in accents:
        all_selected = [row for fold in folds for row in selected[(accent, fold)]]
        for layer in layers:
            for alpha in alphas:
                results = [
                    row
                    for fold in folds
                    for row in read_jsonl(combo_path(args.output_dir, accent, fold, layer, alpha))
                ]
                metrics = paired_summary(
                    all_selected,
                    results,
                    stable_seed((accent, layer, alpha), args.seed),
                    args.bootstrap_samples,
                )
                accent_summaries.append(
                    {"accent": accent, "layer": layer, "alpha": alpha, **metrics}
                )

    rankings = {}
    for accent in accents:
        complete = [
            row for row in accent_summaries if row["accent"] == accent and row["complete"]
        ]
        rankings[accent] = sorted(
            complete, key=lambda row: row["delta_macro_utterance_wer"]
        )
    payload = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "model": str(args.model.resolve()),
            "baseline": str(args.baseline.resolve()),
            "vectors_base": str(args.vectors_base.resolve()),
            "accents": accents,
            "folds": folds,
            "layers": layers,
            "alphas": alphas,
            "target_per_fold": args.target_per_fold,
            "selection_mode": args.selection_mode,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "direction_normalized": True,
            "hidden_state_norm_preserved": False,
            "bootstrap_samples": args.bootstrap_samples,
        },
        "fold_summaries": fold_summaries,
        "accent_summaries": accent_summaries,
        "rankings": rankings,
    }
    atomic_json(args.output_dir / "summary.json", payload)
    return payload


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    accents = [part.strip().lower() for part in args.accents.split(",") if part.strip()]
    folds = parse_ints(args.folds)
    layers = parse_ints(args.layers)
    alphas = parse_floats(args.alphas)
    if (
        args.selection_mode == "balanced"
        and (args.target_per_fold <= 0 or args.target_per_fold % 2)
    ):
        raise ValueError("--target-per-fold must be a positive even number")
    if not layers or min(layers) < 0 or max(layers) >= 32:
        raise ValueError("Layers must be between 0 and 31")

    splits = json.loads(args.splits.read_text())
    baseline_rows = read_jsonl(args.baseline)
    selected = freeze_selection(args, splits, baseline_rows, accents, folds)
    manifest = {
        "model": str(args.model.resolve()),
        "splits": str(args.splits.resolve()),
        "baseline": str(args.baseline.resolve()),
        "vectors_base": str(args.vectors_base.resolve()),
        "prompt": DEFAULT_PROMPT,
        "sample_rate": args.sample_rate,
        "max_new_tokens": args.max_new_tokens,
        "direction_normalized": True,
        "hidden_state_norm_preserved": False,
        "selection_mode": args.selection_mode,
    }
    manifest_path = args.output_dir / "run_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError(f"Incompatible run manifest: {manifest_path}")
    atomic_json(manifest_path, manifest)

    if not args.selection_only and not args.summarize_only:
        any_pending = False
        for accent in accents:
            for fold in folds:
                expected_keys = {row["key"] for row in selected[(accent, fold)]}
                for layer in layers:
                    for alpha in alphas:
                        actual = {
                            row["key"]
                            for row in read_jsonl(
                                combo_path(args.output_dir, accent, fold, layer, alpha)
                            )
                        }
                        any_pending |= actual != expected_keys
        if any_pending:
            model, processor = load_model(args)
            for accent in accents:
                for fold in folds:
                    for layer in layers:
                        for alpha in alphas:
                            run_combo(
                                selected[(accent, fold)],
                                model,
                                processor,
                                args,
                                accent,
                                fold,
                                layer,
                                alpha,
                            )
        else:
            LOGGER.info("Every requested combination is already complete")

    summary = write_summary(args, selected, accents, folds, layers, alphas)
    for accent in accents:
        ranking = summary["rankings"][accent]
        if ranking:
            best = ranking[0]
            LOGGER.info(
                "%s best: L%d alpha=%g, macro %.2f%% -> %.2f%% (delta %+.2f pp)",
                accent,
                best["layer"],
                best["alpha"],
                100 * best["baseline_macro_utterance_wer"],
                100 * best["steered_macro_utterance_wer"],
                100 * best["delta_macro_utterance_wer"],
            )
    LOGGER.info("Summary: %s", args.output_dir / "summary.json")


if __name__ == "__main__":
    main()
