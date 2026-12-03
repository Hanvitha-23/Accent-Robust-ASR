#!/usr/bin/env python3
"""
Orchestrate the full leave-out experiment pipeline.

For each split: compute mean shift vectors → run eval.
Supports mean shift sharing: splits with identical mean_shift_pair_ids
reuse already-computed vectors via symlinks.

Usage (VCTK single_sweep):
    python run_leaveout.py --run-all --accent scottish
    python run_leaveout.py --aggregate

Usage (L2Arctic all_layer):
    python run_leaveout.py --run-all --accent hindi \
        --eval-script leaveout_eval_all_layer.py \
        --splits-file ../../experiment_outcome/leaveout_l2arctic/splits.json \
        --dataset-file ../../data/l2arctic_locate_dataset.json \
        --output-base ../../experiment_outcome/leaveout_l2arctic/all_layer \
        --target-override "control=200"
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

# Defaults (VCTK) — overridable via CLI
DEFAULT_SPLITS_FILE = PROJECT_ROOT / "experiment_outcome" / "leaveout_vctk" / "splits.json"
DEFAULT_DATASET_FILE = PROJECT_ROOT / "data" / "vctk_locate_dataset.json"
DEFAULT_OUTPUT_BASE = PROJECT_ROOT / "experiment_outcome" / "leaveout_vctk" / "single_sweep"

TARGET_SAMPLES = {
    "control": 0,
    "leave_speaker": 9999,
    "leave_sentence": 200,
    "leave_both": 200,
}

FOLD_TARGET_DEFAULT = 50


def ms_hash(pair_ids: list) -> str:
    """Hash mean_shift_pair_ids to detect reusable mean shift vectors."""
    return hashlib.md5(json.dumps(sorted(pair_ids)).encode()).hexdigest()[:12]


def get_target_samples(accent: str, split_name: str, condition: str,
                       fold_target: int = FOLD_TARGET_DEFAULT,
                       target_overrides: dict = None) -> int:
    """Determine target sample count for eval."""
    targets = {**TARGET_SAMPLES, **(target_overrides or {})}
    is_fold = "fold" in split_name
    if is_fold:
        return fold_target
    return targets.get(condition, 200)


def run_split(accent: str, split_name: str, split_data: dict,
              ms_cache: dict, splits_file: Path, dataset_file: Path,
              eval_script: str = "leaveout_eval_single_sweep.py",
              output_base: Path = None, extra_eval_args: list = None,
              fold_target: int = FOLD_TARGET_DEFAULT,
              target_overrides: dict = None):
    """Run compute_mean_shift + eval for one split."""
    if output_base is None:
        output_base = DEFAULT_OUTPUT_BASE
    split_dir = output_base / accent / split_name
    condition = split_data["condition"]

    ms_done_marker = split_dir / "mean_shift_vectors" / "audio_tower_layers_31.npy"
    eval_done_marker = split_dir / "summary.json"

    # Phase 1: compute mean shift (or reuse from cache)
    pair_ids = split_data["mean_shift_pair_ids"]
    h = ms_hash(pair_ids)

    if ms_done_marker.exists():
        print(f"  [skip] Mean shift already exists for {accent}/{split_name}")
    elif h in ms_cache:
        src = ms_cache[h]
        split_dir.mkdir(parents=True, exist_ok=True)
        dst = split_dir / "mean_shift_vectors"
        if not dst.exists():
            os.symlink(src, dst)
            print(f"  [reuse] Symlinked mean shift from {src.parent.name}")
        else:
            print(f"  [skip] Mean shift link already exists")
    else:
        print(f"  [compute] Computing mean shift for {accent}/{split_name}...")
        cmd = [
            sys.executable, str(SCRIPT_DIR / "compute_mean_shift.py"),
            "--splits", str(splits_file),
            "--dataset", str(dataset_file),
            "--accent", accent,
            "--split-name", split_name,
            "--output-dir", str(split_dir),
        ]
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            print(f"  [ERROR] compute_mean_shift failed for {accent}/{split_name}")
            return False

    # Register in cache
    ms_dir = split_dir / "mean_shift_vectors"
    if ms_dir.exists() and h not in ms_cache:
        ms_cache[h] = ms_dir.resolve()

    # Phase 2: eval
    if eval_done_marker.exists():
        print(f"  [skip] Eval already done for {accent}/{split_name}")
    else:
        target = get_target_samples(accent, split_name, condition,
                                    fold_target=fold_target,
                                    target_overrides=target_overrides)
        print(f"  [eval] Running eval for {accent}/{split_name} (target={target})...")
        cmd = [
            sys.executable, str(SCRIPT_DIR / eval_script),
            "--splits", str(splits_file),
            "--dataset", str(dataset_file),
            "--accent", accent,
            "--split-name", split_name,
            "--split-dir", str(split_dir),
            "--target-samples", str(target),
        ]
        if extra_eval_args:
            cmd.extend(extra_eval_args)
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            print(f"  [ERROR] leaveout_eval failed for {accent}/{split_name}")
            return False

    return True


def run_all(accents: list, splits_file: Path, dataset_file: Path,
            eval_script: str = "leaveout_eval_single_sweep.py",
            output_base: Path = None, extra_eval_args: list = None,
            fold_target: int = FOLD_TARGET_DEFAULT,
            target_overrides: dict = None, conditions_filter: set = None):
    if output_base is None:
        output_base = DEFAULT_OUTPUT_BASE
    with open(splits_file) as f:
        splits = json.load(f)

    for accent in accents:
        if accent not in splits:
            print(f"[WARN] No splits for accent: {accent}")
            continue

        accent_splits = splits[accent]

        if conditions_filter:
            accent_splits = {k: v for k, v in accent_splits.items()
                            if v["condition"] in conditions_filter}

        print(f"\n{'='*60}")
        print(f"Accent: {accent} ({len(accent_splits)} splits)")
        print(f"{'='*60}")

        ms_cache = {}
        for split_name in sorted(accent_splits.keys()):
            print(f"\n--- {split_name} ---")
            run_split(accent, split_name, accent_splits[split_name], ms_cache,
                      splits_file=splits_file, dataset_file=dataset_file,
                      eval_script=eval_script, output_base=output_base,
                      extra_eval_args=extra_eval_args, fold_target=fold_target,
                      target_overrides=target_overrides)


def aggregate(splits_file: Path, output_base: Path = None):
    import numpy as np

    if output_base is None:
        output_base = DEFAULT_OUTPUT_BASE

    with open(splits_file) as f:
        splits = json.load(f)

    agg = {}
    for accent in splits:
        agg[accent] = {}
        for split_name, split_data in sorted(splits[accent].items()):
            summary_file = output_base / accent / split_name / "summary.json"
            if not summary_file.exists():
                print(f"[skip] {accent}/{split_name}: no summary.json")
                continue
            with open(summary_file) as f:
                summary = json.load(f)

            agg[accent][split_name] = {
                "condition": split_data["condition"],
                "held_out_speakers": split_data.get("held_out_speakers", []),
                "n_total": summary["metadata"]["n_total_selected"],
                "n_wer0": summary["metadata"]["n_wer0"],
                "n_wer_pos": summary["metadata"]["n_wer_positive"],
                "baseline_all_wer": summary["baseline"]["all_mean_wer"],
                "best_layer": summary["best"]["layer"],
                "best_alpha": summary["best"]["alpha"],
                "best_delta_wer": summary["best"]["delta_wer"],
            }

    # Aggregate folds for SA leave_speaker and leave_both
    fold_agg = {}
    for accent, splits_data in agg.items():
        fold_agg[accent] = {}
        by_condition = {}
        for split_name, data in splits_data.items():
            cond = data["condition"]
            if cond not in by_condition:
                by_condition[cond] = []
            by_condition[cond].append({"name": split_name, **data})

        for cond, entries in sorted(by_condition.items()):
            deltas = [e["best_delta_wer"] for e in entries if e["best_delta_wer"] is not None]
            if deltas:
                fold_agg[accent][cond] = {
                    "n_splits": len(entries),
                    "total_n_wer_pos": sum(e["n_wer_pos"] for e in entries),
                    "mean_best_delta_wer": round(float(np.mean(deltas)), 4),
                    "std_best_delta_wer": round(float(np.std(deltas)), 4),
                    "per_split": entries,
                }

    output = {"per_split": agg, "per_condition": fold_agg}
    out_file = output_base / "aggregate_summary.json"
    with open(out_file, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n{'='*70}")
    print("LEAVE-OUT EXPERIMENT SUMMARY")
    print(f"{'='*70}")
    for accent, conds in fold_agg.items():
        print(f"\n  {accent.upper()}")
        print(f"  {'Condition':<20} {'#splits':>8} {'#WER>0':>8} {'ΔBest':>10} {'±std':>8}")
        print(f"  {'-'*54}")
        for cond, stats in sorted(conds.items()):
            print(f"  {cond:<20} {stats['n_splits']:>8d} {stats['total_n_wer_pos']:>8d} "
                  f"{stats['mean_best_delta_wer']:>+10.4f} {stats['std_best_delta_wer']:>8.4f}")

    print(f"\nSaved to {out_file}")


def main():
    parser = argparse.ArgumentParser(description="Leave-out experiment orchestrator")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--accent", type=str, default=None,
                        help="Comma-separated accents (default: all in splits file)")
    parser.add_argument("--eval-script", type=str, default="leaveout_eval_single_sweep.py",
                        help="Which eval script to use (default: leaveout_eval_single_sweep.py)")
    parser.add_argument("--output-base", type=str, default=None,
                        help="Output base dir (default: experiment_outcome/leaveout_vctk/single_sweep)")
    parser.add_argument("--eval-args", type=str, default=None,
                        help="Extra args to pass to eval script, e.g. '--alphas 0.1,0.5'")
    parser.add_argument("--splits-file", type=str, default=None,
                        help="Path to splits.json (default: experiment_outcome/leaveout_vctk/splits.json)")
    parser.add_argument("--dataset-file", type=str, default=None,
                        help="Path to dataset JSON (default: data/vctk_locate_dataset.json)")
    parser.add_argument("--fold-target", type=int, default=FOLD_TARGET_DEFAULT,
                        help="Target sample count per CV fold (default: 50)")
    parser.add_argument("--target-override", type=str, default=None,
                        help="Override default target samples, e.g. 'control=200,leave_speaker=200'")
    parser.add_argument("--conditions", type=str, default=None,
                        help="Only run these conditions, e.g. 'control,leave_both'")
    args = parser.parse_args()

    if not args.run_all and not args.aggregate:
        parser.error("Specify --run-all and/or --aggregate")

    splits_file = Path(args.splits_file).resolve() if args.splits_file else DEFAULT_SPLITS_FILE
    dataset_file = Path(args.dataset_file).resolve() if args.dataset_file else DEFAULT_DATASET_FILE
    output_base = Path(args.output_base).resolve() if args.output_base else None

    # Determine accents: from CLI, or all keys in splits file
    if args.accent:
        accents = args.accent.split(",")
    else:
        with open(splits_file) as f:
            accents = list(json.load(f).keys())

    extra_eval_args = args.eval_args.split() if args.eval_args else None

    target_overrides = None
    if args.target_override:
        target_overrides = {}
        for item in args.target_override.split(","):
            k, v = item.split("=")
            target_overrides[k.strip()] = int(v.strip())

    conditions_filter = None
    if args.conditions:
        conditions_filter = set(c.strip() for c in args.conditions.split(","))

    if args.run_all:
        run_all(accents, splits_file=splits_file, dataset_file=dataset_file,
                eval_script=args.eval_script, output_base=output_base,
                extra_eval_args=extra_eval_args, fold_target=args.fold_target,
                target_overrides=target_overrides, conditions_filter=conditions_filter)
    if args.aggregate:
        aggregate(splits_file=splits_file, output_base=output_base)


if __name__ == "__main__":
    main()
