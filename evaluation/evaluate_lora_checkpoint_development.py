#!/usr/bin/env python3
"""Evaluate a collection of saved LoRA adapters on strict split data."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from peft import PeftModel

import evaluate_carts_lora as ec
import evaluate_l2arctic_global_steering as ge
from evaluate_l2arctic_adaptive_alpha import ACCENTS, FOLDS, full_metrics, read_json, row_from_split, strict_key


ROOT = Path(__file__).resolve().parents[1]


def checkpoint(fold_root: Path, epoch: int) -> Path:
    if epoch == 0:
        return fold_root
    options = sorted(fold_root.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[-1]))
    if not options:
        raise FileNotFoundError(f"No checkpoints under {fold_root}")
    # save_total_limit=2 retained epochs two and three in the original run.
    if epoch not in (2, 3):
        raise ValueError("Only retained epochs 2 and 3 are available")
    return options[0] if epoch == 2 else options[-1]


def load(args):
    base, processor = ge.load_model(SimpleNamespace(
        model=args.model, max_memory_per_gpu="9GiB", cpu_memory="64GiB"
    ))
    targets = args.targets
    first = ec.fold_label(*targets[0])
    first_path = checkpoint(args.lora_root / first, args.epoch)
    model = PeftModel.from_pretrained(base, first_path, adapter_name=first, is_trainable=False)
    for accent, fold in targets:
        name = ec.fold_label(accent, fold)
        if name != first:
            model.load_adapter(checkpoint(args.lora_root / name, args.epoch), adapter_name=name, is_trainable=False)
    model.eval(); return model, processor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch", type=int, required=True, choices=(0, 2, 3),
                        help="0 evaluates the final adapter; 2/3 select a retained checkpoint")
    parser.add_argument("--lora-root", type=Path, default=ROOT / "experiment_outcome/finetune/l2arctic_all_layers_2080ti")
    parser.add_argument("--strict-splits", type=Path, default=ROOT / "finetune/data/l2arctic_strict_aligned_splits.json")
    parser.add_argument("--model", type=Path, default=ge.DEFAULT_MODEL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--only", help="Optional single fold such as arabic_fold1")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--allow-heldout-test", action="store_true",
                        help="Required safety acknowledgement when --split test is used")
    args = parser.parse_args()
    if args.split == "test" and not args.allow_heldout_test:
        parser.error("--split test requires --allow-heldout-test after development selection is frozen")
    if args.only:
        accent, fold_text = args.only.rsplit("_fold", 1)
        args.targets = [(accent, int(fold_text))]
    else:
        args.targets = [(accent, fold) for accent in ACCENTS for fold in FOLDS]
    label = "final" if args.epoch == 0 else f"epoch{args.epoch}"
    args.output = args.output or ROOT / f"experiment_outcome/finetune/checkpoint_{args.split}/{label}"
    args.output.mkdir(parents=True, exist_ok=True)
    strict = read_json(args.strict_splits); model, processor = load(args)
    scores = []
    for accent, fold in args.targets:
        model.set_adapter(ec.fold_label(accent, fold))
        rows = [row_from_split(item, accent, fold) for item in strict["accents"][strict_key(accent, fold)][args.split]]
        ec.run_config(rows, model, processor, ec.CONFIG_BY_NAME["lora_only"], accent, fold,
                      args.output, args.output, args)
        generated = ec.read_jsonl(ec.prediction_path(args.output, accent, fold, "lora_only"))
        hypotheses = {row["key"]: row["steered_hypothesis"] for row in generated}
        scores.append({"accent": accent, "fold": fold, **full_metrics(rows, hypotheses)})
    pooled = {}
    for accent in sorted({accent for accent, _fold in args.targets}):
        rows, hypotheses = [], {}
        for selected_accent, fold in args.targets:
            if selected_accent != accent:
                continue
            selected = [row_from_split(item, accent, fold) for item in strict["accents"][strict_key(accent, fold)][args.split]]
            generated = ec.read_jsonl(ec.prediction_path(args.output, accent, fold, "lora_only"))
            rows.extend(selected); hypotheses.update({row["key"]: row["steered_hypothesis"] for row in generated})
        pooled[accent] = full_metrics(rows, hypotheses)
    with (args.output / "fold_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scores[0])); writer.writeheader(); writer.writerows(scores)
    (args.output / "accent_pooled_scores.json").write_text(json.dumps(pooled, indent=2) + "\n")
    for accent, metrics in pooled.items():
        print(f"{accent}: epoch{args.epoch} {args.split} WER={100*metrics['corpus_wer']:.3f}% exact={metrics['exact_matches']}")


if __name__ == "__main__":
    main()
