#!/usr/bin/env python3
"""Choose one energy-normalized multi-layer configuration per accent on dev."""
from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import evaluate_l2arctic_global_steering as ge
import evaluate_l2arctic_multilayer_strict as ml
import evaluate_l2arctic_pooled_multilayer as pooled
from evaluate_l2arctic_adaptive_alpha import ACCENTS, FOLDS, atomic_json, baseline_test_rows, steering_fold


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ml.DEFAULT_OUTPUT)
    parser.add_argument("--baseline", type=Path, default=ge.DEFAULT_BASELINE)
    parser.add_argument("--global-output", type=Path, default=ml.ms.DEFAULT_OUTPUT)
    parser.add_argument("--model", type=Path, default=ge.DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def accent_rankings(selection):
    results = {}
    for accent in ACCENTS:
        totals = defaultdict(lambda: {"word_errors": 0, "reference_words": 0,
                                      "exact_matches": 0, "utterances": 0})
        for key, fold in selection.items():
            if not key.startswith(accent + "/"):
                continue
            for score in fold["development_scores"]:
                item = totals[score["configuration"]]
                for field in item:
                    item[field] += int(score[field])
        ranking = [{"configuration": name, **counts,
                    "corpus_wer": counts["word_errors"] / counts["reference_words"]}
                   for name, counts in totals.items()]
        ranking.sort(key=lambda item: (
            item["corpus_wer"], len(ml.CONFIG_BY_NAME[item["configuration"]]["layers"]),
            ml.CONFIG_BY_NAME[item["configuration"]]["total_strength"], item["configuration"]))
        results[accent] = ranking
    return results


def reuse(output, baseline, accent, fold, config):
    expected = {row["key"] for row in baseline_test_rows(baseline, accent, fold)}
    target = ml.prediction_path(output / "heldout_test_accent_pooled", accent, fold, config)
    for root in (output / "heldout_test", output / "heldout_test_pooled"):
        source = ml.prediction_path(root, accent, fold, config)
        if source.exists() and {row["key"] for row in ge.read_jsonl(source)} == expected:
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
            return True
    return False


def main():
    args = parse_args(); selection = json.loads((args.output / "multilayer_selection.json").read_text())
    rankings = accent_rankings(selection)
    chosen = {accent: rankings[accent][0]["configuration"] for accent in ACCENTS}
    atomic_json(args.output / "accent_pooled_multilayer_selection.json", {
        "selection_partition": "four strict development folds pooled within each accent",
        "selection_metric": "micro/corpus WER", "selected_by_accent": chosen,
        "rankings": rankings, "test_data_used_for_selection": False,
    })
    baseline = ge.read_jsonl(args.baseline); needed = []
    for accent in ACCENTS:
        for fold in FOLDS:
            if not reuse(args.output, baseline, accent, fold, chosen[accent]):
                needed.append((accent, fold))
    if needed:
        model, processor = ge.load_model(SimpleNamespace(
            model=args.model, output=args.output, max_memory_per_gpu="9GiB", cpu_memory="64GiB"))
        run_args = SimpleNamespace(output=args.output, sample_rate=16000,
                                   max_new_tokens=50, batch_size=args.batch_size)
        for accent, fold in needed:
            config = ml.CONFIG_BY_NAME[chosen[accent]]
            ml.run_config(baseline_test_rows(baseline, accent, fold), model, processor,
                          run_args, config, accent, fold, args.output / "heldout_test_accent_pooled")

    # The established summary routine expects one configuration name; create a
    # small local equivalent with accent-specific paths.
    baseline_by_key = {row["key"]: row for row in baseline}; references = []
    hypotheses = {"baseline": {}, "global_l18_a5": {}, "accent_pooled_multilayer": {}}
    folds = []
    for accent in ACCENTS:
        for fold in FOLDS:
            refs = baseline_test_rows(baseline, accent, fold); config = chosen[accent]
            candidate = {row["key"]: row["steered_hypothesis"] for row in ge.read_jsonl(
                ml.prediction_path(args.output / "heldout_test_accent_pooled", accent, fold, config))}
            global_h = {row["key"]: row["steered_hypothesis"] for row in ge.read_jsonl(
                args.global_output / "full_test_l18_a5/predictions" / accent /
                steering_fold(fold) / "layer_18_alpha_5.jsonl")}
            base_h = {row["key"]: baseline_by_key[row["key"]]["hypothesis"] for row in refs}
            systems = {"baseline": base_h, "global_l18_a5": global_h,
                       "accent_pooled_multilayer": candidate}
            metrics = {name: pooled.full_metrics(refs, values) for name, values in systems.items()}
            folds.append({"accent": accent, "fold": steering_fold(fold), "configuration": config,
                          **{f"{name}_{key}": value for name, values in metrics.items()
                             for key, value in values.items()}})
            references.extend(refs)
            for name, values in systems.items(): hypotheses[name].update(values)
    overall = {name: pooled.full_metrics(references, values) for name, values in hypotheses.items()}
    atomic_json(args.output / "accent_pooled_multilayer_summary.json",
                {"selected_by_accent": chosen, "overall": overall, "per_fold": folds})
    for name, values in overall.items():
        print(f"{name}: WER={100*values['corpus_wer']:.3f}% CER={100*values['cer']:.3f}% "
              f"exact={values['exact_matches']}")


if __name__ == "__main__":
    main()
