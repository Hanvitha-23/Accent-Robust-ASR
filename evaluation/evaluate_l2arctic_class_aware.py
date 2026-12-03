#!/usr/bin/env python3
"""Evaluate oracle articulatory-class-aware steering at Qwen audio layer 18."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import evaluate_l2arctic_global_steering as ge
from compute_l2arctic_class_shifts import CLASSES, LAYER, class_mask


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ge.DEFAULT_MODEL)
    parser.add_argument("--splits", type=Path, default=ge.DEFAULT_SPLITS)
    parser.add_argument("--baseline", type=Path, default=ge.DEFAULT_BASELINE)
    parser.add_argument("--vectors-base", type=Path, default=ge.DEFAULT_VECTORS / "class_aware_vectors_l18")
    parser.add_argument("--output-dir", type=Path, default=ge.DEFAULT_VECTORS / "class_aware_l18_balanced")
    parser.add_argument("--accents", default="arabic,hindi,spanish")
    parser.add_argument("--folds", default="1,2,3,4")
    parser.add_argument("--alphas", default="0.5,1,2,5")
    parser.add_argument("--selection-mode", choices=("balanced", "all_test"), default="balanced")
    parser.add_argument("--target-per-fold", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--max-memory-per-gpu", default="9GiB")
    parser.add_argument("--cpu-memory", default="64GiB")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--summarize-only", action="store_true")
    return parser.parse_args()


def prediction_path(output, accent, fold, alpha):
    return output / "predictions" / accent / f"leave_both_fold{fold}" / f"layer_18_class_aware_alpha_{ge.alpha_slug(alpha)}.jsonl"


def load_directions(base, accent, fold):
    root = base / accent / f"leave_both_fold{fold}" / "class_shift_vectors"
    values = []
    for name in CLASSES:
        value = np.load(root / f"{name}.npy")
        if value.shape != (1280,) or not np.isfinite(value).all():
            raise ValueError(f"invalid direction: {root / (name + '.npy')}")
        value = value / max(float(np.linalg.norm(value)), 1e-8)
        values.append(value)
    return np.stack(values)


def generate_batch(batch, model, processor, directions, alpha, args):
    audios = [ge.load_audio(row["audio_path"], args.sample_rate) for row in batch]
    masks = torch.from_numpy(np.stack([class_mask(row["audio_path"]) for row in batch]))
    inputs = processor(
        text=[ge.DEFAULT_PROMPT] * len(batch),
        audio=audios,
        sampling_rate=args.sample_rate,
        return_tensors="pt",
        padding=True,
    ).to(model.device)
    input_length = inputs.input_ids.shape[1]
    module = model.audio_tower.layers[LAYER]
    direction_tensor = torch.from_numpy(directions).float().to(module.self_attn.q_proj.weight.device)

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] > masks.shape[2]:
            raise ValueError(
                f"encoder time resolution {hidden.shape[1]} exceeds class mask {masks.shape[2]}"
            )
        active = masks[:, :, : hidden.shape[1]].to(hidden.device, dtype=torch.float32)
        if torch.any(active.sum(dim=1) > 1):
            raise ValueError("more than one oracle class assigned to an encoder frame")
        delta = torch.einsum("bct,cd->btd", active, direction_tensor)
        patched = (hidden.float() + alpha * delta).to(hidden.dtype)
        return (patched,) + output[1:] if isinstance(output, tuple) else patched

    handle = module.register_forward_hook(hook)
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1
            )
        torch.cuda.synchronize()
    finally:
        handle.remove()
    elapsed = time.perf_counter() - started
    hypotheses = processor.batch_decode(
        generated[:, input_length:], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    results = []
    for row, hypothesis in zip(batch, hypotheses):
        hypothesis = hypothesis.strip()
        generated_tokens = len(processor.tokenizer(hypothesis, add_special_tokens=False).input_ids)
        metrics = ge.utterance_metrics(row["reference"], hypothesis)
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
                "layer": LAYER,
                "alpha": alpha,
                "oracle_phone_alignment": True,
                "classes": list(CLASSES),
            }
        )
    return results


def run_combo(rows, model, processor, args, accent, fold, alpha):
    output = prediction_path(args.output_dir, accent, fold, alpha)
    existing = ge.read_jsonl(output)
    existing_by_key = {row["key"]: row for row in existing}
    if len(existing) != len(existing_by_key):
        raise ValueError(f"duplicate rows in {output}")
    pending = [row for row in rows if row["key"] not in existing_by_key]
    if not pending:
        return
    directions = load_directions(args.vectors_base, accent, fold)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:
        for start in tqdm(range(0, len(pending), args.batch_size), desc=f"{accent} f{fold} class a={alpha:g}"):
            results = generate_batch(pending[start : start + args.batch_size], model, processor, directions, alpha, args)
            for result in results:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()


def write_summary(args, selected, accents, folds, alphas):
    folds_out = []
    accents_out = []
    for accent in accents:
        for fold in folds:
            for alpha in alphas:
                results = ge.read_jsonl(prediction_path(args.output_dir, accent, fold, alpha))
                metrics = ge.paired_summary(
                    selected[(accent, fold)], results,
                    ge.stable_seed(("class", accent, fold, alpha), args.seed), args.bootstrap_samples,
                )
                folds_out.append({"accent": accent, "fold": f"leave_both_fold{fold}", "alpha": alpha, **metrics})
        all_selected = [row for fold in folds for row in selected[(accent, fold)]]
        for alpha in alphas:
            results = [row for fold in folds for row in ge.read_jsonl(prediction_path(args.output_dir, accent, fold, alpha))]
            metrics = ge.paired_summary(
                all_selected, results, ge.stable_seed(("class", accent, alpha), args.seed), args.bootstrap_samples
            )
            accents_out.append({"accent": accent, "alpha": alpha, **metrics})
    overall = []
    all_selected = [row for accent in accents for fold in folds for row in selected[(accent, fold)]]
    for alpha in alphas:
        results = [
            row for accent in accents for fold in folds
            for row in ge.read_jsonl(prediction_path(args.output_dir, accent, fold, alpha))
        ]
        metrics = ge.paired_summary(
            all_selected, results, ge.stable_seed(("class", "overall", alpha), args.seed), args.bootstrap_samples
        )
        overall.append({"alpha": alpha, **metrics})
    payload = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(), "layer": LAYER,
            "classes": list(CLASSES), "oracle_phone_alignment": True,
            "selection_mode": args.selection_mode, "alphas": alphas,
        },
        "fold_summaries": folds_out,
        "accent_summaries": accents_out,
        "overall_summaries": overall,
    }
    ge.atomic_json(args.output_dir / "summary.json", payload)
    return payload


def main():
    args = parse_args()
    accents = [x.strip() for x in args.accents.split(",") if x.strip()]
    folds = ge.parse_ints(args.folds)
    alphas = ge.parse_floats(args.alphas)
    splits = json.loads(args.splits.read_text())
    baseline = ge.read_jsonl(args.baseline)
    selected = ge.freeze_selection(args, splits, baseline, accents, folds)
    manifest = {
        "model": str(args.model.resolve()), "vectors_base": str(args.vectors_base.resolve()),
        "layer": LAYER, "classes": list(CLASSES), "oracle_phone_alignment": True,
        "selection_mode": args.selection_mode, "max_new_tokens": args.max_new_tokens,
    }
    manifest_path = args.output_dir / "run_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError(f"incompatible manifest: {manifest_path}")
    ge.atomic_json(manifest_path, manifest)
    if not args.summarize_only:
        pending = False
        for accent in accents:
            for fold in folds:
                expected = {x["key"] for x in selected[(accent, fold)]}
                for alpha in alphas:
                    actual = {x["key"] for x in ge.read_jsonl(prediction_path(args.output_dir, accent, fold, alpha))}
                    pending |= expected != actual
        if pending:
            model, processor = ge.load_model(args)
            for accent in accents:
                for fold in folds:
                    for alpha in alphas:
                        run_combo(selected[(accent, fold)], model, processor, args, accent, fold, alpha)
    summary = write_summary(args, selected, accents, folds, alphas)
    for row in summary["overall_summaries"]:
        print(
            f"alpha={row['alpha']:g}: corpus WER {100*row['baseline_corpus_wer']:.3f}% -> "
            f"{100*row['steered_corpus_wer']:.3f}% ({100*row['delta_corpus_wer']:+.3f} pp)"
        )


if __name__ == "__main__":
    main()
