#!/usr/bin/env python3
"""Reproducible multi-GPU baseline ASR evaluation for strict-aligned L2-ARCTIC folds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import random
import string
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
import soundfile as sf
import soxr
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

LOG = logging.getLogger("baseline_asr")
DEFAULT_PROMPT = (
    "<|audio_bos|><|AUDIO|><|audio_eos|>"
    "Identify the words spoken by the speaker and transcribe:"
)
DEFAULT_ACCENTS = ("arabic", "hindi", "spanish")
NORMALIZATION = "lowercase_ascii_punctuation_removed_whitespace_collapsed_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen2-Audio on strict-aligned L2-ARCTIC leave-both folds."
    )
    parser.add_argument(
        "--splits",
        default="finetune/data/l2arctic_strict_aligned_splits.json",
    )
    parser.add_argument(
        "--model",
        default=".cache/huggingface/models--Qwen--Qwen2-Audio-7B/"
        "snapshots/dd84470756e6277a71d4d7188773a43cde92696e",
    )
    parser.add_argument("--accents", default=",".join(DEFAULT_ACCENTS))
    parser.add_argument(
        "--folds",
        default="all",
        help="all, or comma-separated fold suffixes such as leave_both_fold1",
    )
    parser.add_argument(
        "--output-dir",
        default="experiment_outcome/baseline_l2arctic/full",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-memory-per-gpu", default="9GiB")
    parser.add_argument("--cpu-memory", default="32GiB")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--max-samples-per-fold",
        type=int,
        default=0,
        help="0 evaluates every item; positive values select a deterministic pilot subset.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--metrics-only", action="store_true")
    return parser.parse_args()


def normalize_text(text: str) -> str:
    table = str.maketrans("", "", string.punctuation)
    return " ".join((text or "").lower().translate(table).split())


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_fold_names(folds_arg: str) -> set[str] | None:
    if folds_arg.strip().lower() == "all":
        return None
    return {item.strip() for item in folds_arg.split(",") if item.strip()}


def load_selected_samples(args: argparse.Namespace) -> list[dict[str, Any]]:
    split_path = Path(args.splits).resolve()
    with split_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)

    accents = {item.strip().lower() for item in args.accents.split(",") if item.strip()}
    wanted_folds = selected_fold_names(args.folds)
    samples: list[dict[str, Any]] = []

    for split_key, split_data in sorted(payload["accents"].items()):
        accent, fold = split_key.split("/", 1)
        if accent not in accents:
            continue
        if wanted_folds is not None and fold not in wanted_folds:
            continue
        if not fold.startswith("leave_both_fold"):
            continue

        fold_samples = sorted(
            split_data["test"],
            key=lambda item: (item["speaker_id"], item["sentence_id"], item["audio"]),
        )
        if args.max_samples_per_fold > 0 and len(fold_samples) > args.max_samples_per_fold:
            rng = random.Random(f"{args.seed}:{split_key}")
            fold_samples = sorted(
                rng.sample(fold_samples, args.max_samples_per_fold),
                key=lambda item: (item["speaker_id"], item["sentence_id"], item["audio"]),
            )

        for item in fold_samples:
            audio_path = str(Path(item["audio"]).resolve())
            samples.append(
                {
                    "key": f"{accent}|{fold}|{audio_path}",
                    "accent": accent,
                    "fold": fold,
                    "speaker_id": item["speaker_id"],
                    "sentence_id": item["sentence_id"],
                    "audio_path": audio_path,
                    "reference": item["text"],
                }
            )
    if not samples:
        raise ValueError("No samples matched the requested accents/folds.")
    return samples


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows


def utterance_metrics(reference: str, hypothesis: str) -> dict[str, Any]:
    ref_norm = normalize_text(reference)
    hyp_norm = normalize_text(hypothesis)
    word = jiwer.process_words(ref_norm, hyp_norm)
    char_ref = ref_norm.replace(" ", "")
    char_hyp = hyp_norm.replace(" ", "")
    char = jiwer.process_characters(char_ref, char_hyp)
    ref_words = word.hits + word.substitutions + word.deletions
    ref_chars = char.hits + char.substitutions + char.deletions
    return {
        "reference_normalized": ref_norm,
        "hypothesis_normalized": hyp_norm,
        "word_hits": int(word.hits),
        "word_substitutions": int(word.substitutions),
        "word_deletions": int(word.deletions),
        "word_insertions": int(word.insertions),
        "reference_words": int(ref_words),
        "wer": float(word.wer),
        "char_hits": int(char.hits),
        "char_substitutions": int(char.substitutions),
        "char_deletions": int(char.deletions),
        "char_insertions": int(char.insertions),
        "reference_chars_no_spaces": int(ref_chars),
        "cer_no_spaces": float(char.cer),
        "exact_match": ref_norm == hyp_norm,
    }


def bootstrap_wer_ci(
    rows: list[dict[str, Any]], seed: int, samples: int
) -> list[float] | None:
    if samples <= 0 or len(rows) < 2:
        return None
    errors = np.asarray(
        [
            row["word_substitutions"]
            + row["word_deletions"]
            + row["word_insertions"]
            for row in rows
        ],
        dtype=np.float64,
    )
    denominators = np.asarray([row["reference_words"] for row in rows], dtype=np.float64)
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        chosen = rng.integers(0, len(rows), size=len(rows))
        denominator = denominators[chosen].sum()
        estimates[index] = errors[chosen].sum() / denominator if denominator else np.nan
    low, high = np.nanpercentile(estimates, [2.5, 97.5])
    return [round(float(low), 6), round(float(high), 6)]


def aggregate_rows(
    rows: list[dict[str, Any]], seed: int, bootstrap_samples: int
) -> dict[str, Any]:
    substitutions = sum(row["word_substitutions"] for row in rows)
    deletions = sum(row["word_deletions"] for row in rows)
    insertions = sum(row["word_insertions"] for row in rows)
    hits = sum(row["word_hits"] for row in rows)
    ref_words = sum(row["reference_words"] for row in rows)
    char_errors = sum(
        row["char_substitutions"] + row["char_deletions"] + row["char_insertions"]
        for row in rows
    )
    ref_chars = sum(row["reference_chars_no_spaces"] for row in rows)
    word_errors = substitutions + deletions + insertions
    return {
        "num_utterances": len(rows),
        "audio_hours": round(sum(row["audio_seconds"] for row in rows) / 3600, 6),
        "reference_words": ref_words,
        "hits": hits,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "generation_cap_hits": sum(
            bool(row.get("hit_generation_cap", False)) for row in rows
        ),
        "generation_cap_hit_rate": round(
            sum(bool(row.get("hit_generation_cap", False)) for row in rows)
            / len(rows),
            8,
        )
        if rows
        else None,
        "wer": round(word_errors / ref_words, 6) if ref_words else None,
        "wer_percent": round(100 * word_errors / ref_words, 4) if ref_words else None,
        "substitution_rate": round(substitutions / ref_words, 6) if ref_words else None,
        "deletion_rate": round(deletions / ref_words, 6) if ref_words else None,
        "insertion_rate": round(insertions / ref_words, 6) if ref_words else None,
        "cer_no_spaces": round(char_errors / ref_chars, 6) if ref_chars else None,
        "cer_no_spaces_percent": round(100 * char_errors / ref_chars, 4) if ref_chars else None,
        "exact_match_rate": round(
            sum(bool(row["exact_match"]) for row in rows) / len(rows), 6
        )
        if rows
        else None,
        "macro_utterance_wer": round(
            sum(row["wer"] for row in rows) / len(rows), 6
        )
        if rows
        else None,
        "wer_bootstrap_95_ci": bootstrap_wer_ci(rows, seed, bootstrap_samples),
        "bootstrap_unit": "utterance",
        "bootstrap_samples": bootstrap_samples,
    }


def grouped_summary(
    rows: list[dict[str, Any]], field: str, seed: int, bootstrap_samples: int
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[field])].append(row)
    return {
        name: aggregate_rows(group_rows, seed + index + 1, bootstrap_samples)
        for index, (name, group_rows) in enumerate(sorted(groups.items()))
    }


def write_summary(
    rows: list[dict[str, Any]],
    selected_count: int,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict[str, Any]:
    summary = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "model_variant": "qwen2_audio_7b_base",
            "normalization": NORMALIZATION,
            "cer_spaces_removed": True,
            "selected_utterances": selected_count,
            "completed_utterances": len(rows),
            "complete": len(rows) == selected_count,
            "split_protocol": "strict_aligned_leave_both_4fold",
            "seed": args.seed,
            "prompt": args.prompt,
            "sample_rate": args.sample_rate,
            "max_new_tokens": args.max_new_tokens,
            "generation_cap_definition": "decoded tokens >= max_new_tokens - 1",
        },
        "overall": aggregate_rows(rows, args.seed, args.bootstrap_samples),
        "by_accent": grouped_summary(
            rows, "accent", args.seed + 100, args.bootstrap_samples
        ),
        "by_fold": grouped_summary(
            rows, "fold_key", args.seed + 200, args.bootstrap_samples
        ),
        "by_speaker": grouped_summary(
            rows, "speaker_id", args.seed + 300, args.bootstrap_samples
        ),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "group_type",
            "group",
            "num_utterances",
            "reference_words",
            "wer_percent",
            "cer_no_spaces_percent",
            "substitution_rate",
            "deletion_rate",
            "insertion_rate",
            "exact_match_rate",
            "wer_ci_low",
            "wer_ci_high",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        groups = [("overall", "overall", summary["overall"])]
        for group_type in ("by_accent", "by_fold", "by_speaker"):
            groups.extend(
                (group_type, name, metrics)
                for name, metrics in summary[group_type].items()
            )
        for group_type, name, metrics in groups:
            ci = metrics.get("wer_bootstrap_95_ci") or [None, None]
            writer.writerow(
                {
                    "group_type": group_type,
                    "group": name,
                    "num_utterances": metrics["num_utterances"],
                    "reference_words": metrics["reference_words"],
                    "wer_percent": metrics["wer_percent"],
                    "cer_no_spaces_percent": metrics["cer_no_spaces_percent"],
                    "substitution_rate": metrics["substitution_rate"],
                    "deletion_rate": metrics["deletion_rate"],
                    "insertion_rate": metrics["insertion_rate"],
                    "exact_match_rate": metrics["exact_match_rate"],
                    "wer_ci_low": ci[0],
                    "wer_ci_high": ci[1],
                }
            )
    return summary


def load_audio(path: str, target_rate: int) -> tuple[np.ndarray, int, float]:
    audio, source_rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if source_rate != target_rate:
        audio = soxr.resample(audio, source_rate, target_rate, quality="HQ")
    audio = np.asarray(audio, dtype=np.float32)
    return audio, int(source_rate), len(audio) / target_rate


def compatible_run_config(args: argparse.Namespace, split_path: Path) -> dict[str, Any]:
    return {
        "model": str(Path(args.model).resolve()),
        "splits": str(split_path),
        "splits_sha256": file_sha256(split_path),
        "prompt": args.prompt,
        "sample_rate": args.sample_rate,
        "max_new_tokens": args.max_new_tokens,
        "dtype": args.dtype,
        "normalization": NORMALIZATION,
    }


def ensure_run_config(output_dir: Path, config: dict[str, Any]) -> None:
    path = output_dir / "run_config.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous != config:
            raise ValueError(
                f"Incompatible existing run configuration at {path}. "
                "Use a new output directory."
            )
    else:
        path.write_text(json.dumps(config, indent=2) + "\n")


def load_model(args: argparse.Namespace):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this 7B baseline evaluator.")
    dtype = getattr(torch, args.dtype)
    max_memory: dict[int | str, str] = {
        index: args.max_memory_per_gpu for index in range(torch.cuda.device_count())
    }
    max_memory["cpu"] = args.cpu_memory
    LOG.info(
        "Loading %s on %d GPUs with max_memory=%s",
        args.model,
        torch.cuda.device_count(),
        max_memory,
    )
    processor = AutoProcessor.from_pretrained(
        args.model,
        local_files_only=not args.allow_download,
    )
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        args.model,
        dtype=dtype,
        device_map="auto",
        max_memory=max_memory,
        low_cpu_mem_usage=True,
        local_files_only=not args.allow_download,
        attn_implementation="sdpa",
    )
    model.eval()
    LOG.info("Device map: %s", model.hf_device_map)
    return model, processor


def run_batch(
    batch: list[dict[str, Any]],
    model,
    processor,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    audios = []
    audio_metadata = []
    for sample in batch:
        audio, source_rate, duration = load_audio(sample["audio_path"], args.sample_rate)
        audios.append(audio)
        audio_metadata.append((source_rate, duration))

    inputs = processor(
        text=[args.prompt] * len(batch),
        audio=audios,
        sampling_rate=args.sample_rate,
        return_tensors="pt",
        padding=True,
    )
    inputs = inputs.to(model.device)
    input_length = inputs.input_ids.shape[1]
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            num_beams=1,
        )
    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)
    elapsed = time.perf_counter() - started
    generated = generated[:, input_length:]
    hypotheses = processor.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    rows = []
    for sample, hypothesis, (source_rate, duration) in zip(
        batch, hypotheses, audio_metadata
    ):
        hypothesis = hypothesis.strip()
        generated_tokens = len(
            processor.tokenizer(hypothesis, add_special_tokens=False).input_ids
        )
        row = {
            **sample,
            "fold_key": f"{sample['accent']}/{sample['fold']}",
            "hypothesis": hypothesis,
            "generated_tokens": generated_tokens,
            "hit_generation_cap": generated_tokens >= args.max_new_tokens - 1,
            "source_sample_rate": source_rate,
            "model_sample_rate": args.sample_rate,
            "audio_seconds": round(duration, 6),
            "batch_generation_seconds": round(elapsed, 6),
            "batch_size": len(batch),
            "generated_utc": datetime.now(timezone.utc).isoformat(),
        }
        row.update(utterance_metrics(sample["reference"], row["hypothesis"]))
        rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    split_path = Path(args.splits).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_run_config(output_dir, compatible_run_config(args, split_path))

    selected = load_selected_samples(args)
    predictions_path = output_dir / "predictions.jsonl"
    existing_rows = read_jsonl(predictions_path)
    existing_by_key = {row["key"]: row for row in existing_rows}
    selected_keys = {sample["key"] for sample in selected}
    rows = [row for row in existing_rows if row["key"] in selected_keys]
    pending = [sample for sample in selected if sample["key"] not in existing_by_key]

    counts: dict[str, int] = defaultdict(int)
    for sample in selected:
        counts[f"{sample['accent']}/{sample['fold']}"] += 1
    LOG.info("Selected %d utterances across %d folds", len(selected), len(counts))
    for fold_key, count in sorted(counts.items()):
        LOG.info("  %s: %d", fold_key, count)
    LOG.info("Already complete: %d; pending: %d", len(rows), len(pending))

    if args.dry_run:
        return

    if pending and not args.metrics_only:
        model, processor = load_model(args)
        with predictions_path.open("a", encoding="utf-8") as handle:
            for start in tqdm(
                range(0, len(pending), args.batch_size),
                desc="Baseline inference",
            ):
                batch = pending[start : start + args.batch_size]
                new_rows = run_batch(batch, model, processor, args)
                for row in new_rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    rows.append(row)
    elif pending and args.metrics_only:
        LOG.warning(
            "Metrics-only mode: %d selected utterances have no predictions.", len(pending)
        )

    rows.sort(key=lambda row: (row["accent"], row["fold"], row["audio_path"]))
    summary = write_summary(rows, len(selected), args, output_dir)
    LOG.info(
        "Completed %d/%d utterances; overall WER=%s%%; CER(no spaces)=%s%%",
        len(rows),
        len(selected),
        summary["overall"]["wer_percent"],
        summary["overall"]["cer_no_spaces_percent"],
    )
    LOG.info("Results: %s", output_dir)


if __name__ == "__main__":
    main()
