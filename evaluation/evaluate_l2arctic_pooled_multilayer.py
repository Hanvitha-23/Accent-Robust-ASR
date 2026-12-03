#!/usr/bin/env python3
"""Select one multi-layer configuration on pooled strict development data.

This is the lower-variance companion to fold-wise selection.  It aggregates
word errors and reference words across all 12 development folds, freezes one
configuration, and evaluates that same configuration on every held-out test
speaker.  Test hypotheses and references never participate in selection.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import evaluate_l2arctic_global_steering as ge
import evaluate_l2arctic_multilayer_strict as ml
from evaluate_l2arctic_adaptive_alpha import (
    ACCENTS, FOLDS, atomic_json, baseline_test_rows, full_metrics,
    steering_fold,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ml.DEFAULT_OUTPUT)
    parser.add_argument("--baseline", type=Path, default=ge.DEFAULT_BASELINE)
    parser.add_argument("--global-output", type=Path, default=ml.ms.DEFAULT_OUTPUT)
    parser.add_argument("--model", type=Path, default=ge.DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def pooled_ranking(selection):
    totals = defaultdict(lambda: {"word_errors": 0, "reference_words": 0,
                                  "exact_matches": 0, "utterances": 0})
    for fold in selection.values():
        for score in fold["development_scores"]:
            item = totals[score["configuration"]]
            for key in item:
                item[key] += int(score[key])
    ranking = []
    for name, counts in totals.items():
        ranking.append({"configuration": name, **counts,
                        "corpus_wer": counts["word_errors"] / counts["reference_words"]})
    ranking.sort(key=lambda x: (
        x["corpus_wer"], len(ml.CONFIG_BY_NAME[x["configuration"]]["layers"]),
        ml.CONFIG_BY_NAME[x["configuration"]]["total_strength"], x["configuration"],
    ))
    return ranking


def reuse_complete_fold(output, baseline, accent, fold, config):
    source = ml.prediction_path(output / "heldout_test", accent, fold, config)
    target = ml.prediction_path(output / "heldout_test_pooled", accent, fold, config)
    if not source.exists():
        return False
    expected = {row["key"] for row in baseline_test_rows(baseline, accent, fold)}
    if {row["key"] for row in ge.read_jsonl(source)} != expected:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return True


def summarize(output, baseline, config, global_output):
    baseline_by_key = {row["key"]: row for row in baseline}
    references, hypotheses, fold_rows = [], {
        "baseline": {}, "global_l18_a5": {}, "pooled_multilayer": {},
    }, []
    for accent in ACCENTS:
        for fold in FOLDS:
            refs = baseline_test_rows(baseline, accent, fold)
            candidate = {row["key"]: row["steered_hypothesis"] for row in ge.read_jsonl(
                ml.prediction_path(output / "heldout_test_pooled", accent, fold, config))}
            global_h = {row["key"]: row["steered_hypothesis"] for row in ge.read_jsonl(
                global_output / "full_test_l18_a5/predictions" / accent /
                steering_fold(fold) / "layer_18_alpha_5.jsonl")}
            base_h = {row["key"]: baseline_by_key[row["key"]]["hypothesis"] for row in refs}
            expected = {row["key"] for row in refs}
            if set(candidate) != expected or set(global_h) != expected:
                raise RuntimeError(f"incomplete held-out predictions for {accent}/fold{fold}")
            systems = {"baseline": base_h, "global_l18_a5": global_h,
                       "pooled_multilayer": candidate}
            metrics = {name: full_metrics(refs, values) for name, values in systems.items()}
            fold_rows.append({"accent": accent, "fold": steering_fold(fold),
                              "test_speaker": refs[0]["speaker_id"], "configuration": config,
                              **{f"{name}_{key}": value for name, values in metrics.items()
                                 for key, value in values.items()}})
            references.extend(refs)
            for name, values in systems.items():
                hypotheses[name].update(values)
    overall = {name: full_metrics(references, values) for name, values in hypotheses.items()}
    per_accent = []
    for accent in ACCENTS:
        refs = [row for row in references if row["accent"] == accent]
        per_accent.append({"accent": accent, **{
            f"{name}_{key}": value for name, values in hypotheses.items()
            for key, value in full_metrics(refs, values).items()}})
    for path, rows in ((output / "pooled_multilayer_per_fold.csv", fold_rows),
                       (output / "pooled_multilayer_per_accent.csv", per_accent)):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    atomic_json(output / "pooled_multilayer_summary.json",
                {"configuration": config, "overall": overall,
                 "per_accent": per_accent, "per_fold": fold_rows})
    return overall


def main():
    args = parse_args(); started = time.perf_counter()
    selection = json.loads((args.output / "multilayer_selection.json").read_text())
    ranking = pooled_ranking(selection); chosen = ranking[0]["configuration"]
    atomic_json(args.output / "pooled_multilayer_selection.json", {
        "selection_partition": "pooled strict development folds only",
        "selection_metric": "micro/corpus WER",
        "selected_configuration": chosen,
        "ranking": ranking,
        "test_data_used_for_selection": False,
    })
    baseline = ge.read_jsonl(args.baseline)
    needed = []
    for accent in ACCENTS:
        for fold in FOLDS:
            if not reuse_complete_fold(args.output, baseline, accent, fold, chosen):
                needed.append((accent, fold))
    if needed:
        model_args = SimpleNamespace(model=args.model, output=args.output,
                                     max_memory_per_gpu="9GiB", cpu_memory="64GiB")
        model, processor = ge.load_model(model_args)
        run_args = SimpleNamespace(output=args.output, sample_rate=16000,
                                   max_new_tokens=50, batch_size=args.batch_size)
        config = ml.CONFIG_BY_NAME[chosen]
        for accent, fold in needed:
            ml.run_config(baseline_test_rows(baseline, accent, fold), model, processor,
                          run_args, config, accent, fold, args.output / "heldout_test_pooled")
    overall = summarize(args.output, baseline, chosen, args.global_output)
    atomic_json(args.output / "pooled_multilayer_run_manifest.json", {
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "selected_configuration": chosen,
        "selection": "one configuration from pooled strict development corpus WER",
        "test_data_used_for_selection": False,
    })
    for name, values in overall.items():
        print(f"{name}: WER={100*values['corpus_wer']:.3f}% "
              f"CER={100*values['cer']:.3f}% exact={values['exact_matches']}")


if __name__ == "__main__":
    main()
