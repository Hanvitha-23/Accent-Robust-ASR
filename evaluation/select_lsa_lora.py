#!/usr/bin/env python3
"""Freeze accent-level LSA-LoRA versus uniform-LoRA selection on development data."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from evaluate_carts_lora import prediction_path, read_jsonl
from evaluate_l2arctic_adaptive_alpha import ACCENTS, FOLDS, full_metrics, read_json, row_from_split, strict_key


ROOT = Path(__file__).resolve().parents[1]


def hypotheses(root, accent, fold):
    rows = read_jsonl(prediction_path(root, accent, fold, "lora_only"))
    return {row["key"]: row["steered_hypothesis"] for row in rows}


def counts(metrics):
    return {
        "word_errors": metrics["word_errors"],
        "reference_words": metrics["reference_words"],
        "corpus_wer": metrics["corpus_wer"],
        "exact_matches": metrics["exact_matches"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", type=Path, default=ROOT / "finetune/data/l2arctic_strict_aligned_splits.json")
    parser.add_argument("--uniform", type=Path, default=ROOT / "experiment_outcome/carts_asr/development")
    parser.add_argument("--lsa", type=Path, default=ROOT / "experiment_outcome/finetune/l2arctic_layer_sensitivity_lora_development")
    parser.add_argument("--output", type=Path, default=ROOT / "experiment_outcome/finetune/l2arctic_layer_sensitivity_lora_heldout/frozen_selection_before_test.json")
    args = parser.parse_args(); strict = read_json(args.strict)
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_data": "strict development only",
        "test_metrics_used": False,
        "criterion_declared_before_lsa_results": (
            "select LSA-LoRA only when pooled development word errors decrease and "
            "LSA is no worse in at least three of four folds; otherwise use uniform LoRA"
        ),
        "accents": {},
    }
    for accent in ACCENTS:
        all_rows, uniform_all, lsa_all, folds = [], {}, {}, []
        non_worse = 0
        for fold in FOLDS:
            rows = [row_from_split(item, accent, fold) for item in strict["accents"][strict_key(accent, fold)]["validation"]]
            uniform = hypotheses(args.uniform, accent, fold); lsa = hypotheses(args.lsa, accent, fold)
            if set(uniform) != {row["key"] for row in rows} or set(lsa) != {row["key"] for row in rows}:
                raise RuntimeError(f"Incomplete development predictions for {accent} fold {fold}")
            uniform_metrics = full_metrics(rows, uniform); lsa_metrics = full_metrics(rows, lsa)
            non_worse += lsa_metrics["word_errors"] <= uniform_metrics["word_errors"]
            folds.append({
                "fold": fold, "uniform_lora": counts(uniform_metrics),
                "lsa_lora": counts(lsa_metrics),
                "lsa_minus_uniform_word_errors": lsa_metrics["word_errors"] - uniform_metrics["word_errors"],
            })
            all_rows.extend(rows); uniform_all.update(uniform); lsa_all.update(lsa)
        uniform_metrics = full_metrics(all_rows, uniform_all); lsa_metrics = full_metrics(all_rows, lsa_all)
        selected = "lsa_lora" if (
            lsa_metrics["word_errors"] < uniform_metrics["word_errors"] and non_worse >= 3
        ) else "lora"
        result["accents"][accent] = {
            "selected_system": selected,
            "uniform_lora": counts(uniform_metrics), "lsa_lora": counts(lsa_metrics),
            "folds_non_worse": non_worse, "folds": folds,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.write_text(payload)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    args.output.with_suffix(".sha256").write_text(f"{digest}  {args.output.name}\n")
    print(payload); print(f"SHA256 {digest}")


if __name__ == "__main__":
    main()
