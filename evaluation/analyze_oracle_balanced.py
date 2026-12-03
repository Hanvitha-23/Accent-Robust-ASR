#!/usr/bin/env python3
"""Protocol-identical analysis of the 600-item balanced oracle pilot."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cmudict
import numpy as np

import analyze_linguistic_steering_improvements as pa

SYSTEMS = ("baseline", "global", "oracle")


def read_jsonl(path: Path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, scope, system):
    rw = sum(row["ref_words"] for row in rows)
    rc = sum(row["ref_chars"] for row in rows)
    rp = sum(row["ref_phones"] for row in rows)
    return {
        "scope": scope,
        "system": system,
        "utterances": len(rows),
        "word_errors": sum(row[f"{system}_word_errors"] for row in rows),
        "ref_words": rw,
        "corpus_wer": 100 * sum(row[f"{system}_word_errors"] for row in rows) / rw,
        "char_errors": sum(row[f"{system}_char_errors"] for row in rows),
        "ref_chars": rc,
        "cer_no_spaces": 100 * sum(row[f"{system}_char_errors"] for row in rows) / rc,
        "phone_errors": sum(row[f"{system}_phone_errors"] for row in rows),
        "ref_phones": rp,
        "per": 100 * sum(row[f"{system}_phone_errors"] for row in rows) / rp,
        "exact_matches": sum(row[f"{system}_exact"] for row in rows),
    }


def bootstrap(rows, candidate, reference, metric, reps, seed):
    denominator = {"word": "ref_words", "char": "ref_chars", "phone": "ref_phones"}[metric]
    rng = np.random.default_rng(seed)
    values = np.empty(reps)
    for index in range(reps):
        sample = rng.integers(0, len(rows), len(rows))
        den = sum(rows[i][denominator] for i in sample)
        delta = sum(
            rows[i][f"{candidate}_{metric}_errors"] - rows[i][f"{reference}_{metric}_errors"]
            for i in sample
        )
        values[index] = 100 * delta / den
    return np.quantile(values, (0.025, 0.975)).tolist()


def load_predictions(repo: Path):
    oracle_root = repo / "experiment_outcome/linguistic_steering_improvements/oracle_class_aware/balanced_alpha5/predictions"
    global_root = repo / "experiment_outcome/global_steering_l2arctic/balanced_pilot_l15_l19/predictions"
    oracle = {}
    global_predictions = {}
    for path in oracle_root.rglob("layer_18_class_aware_alpha_5.jsonl"):
        for row in read_jsonl(path):
            oracle[row["audio_path"]] = row
    for path in global_root.rglob("layer_18_alpha_5.jsonl"):
        for row in read_jsonl(path):
            global_predictions[row["audio_path"]] = row
    if len(oracle) != 600:
        raise ValueError(f"expected 600 oracle predictions, found {len(oracle)}")
    if not set(oracle) <= set(global_predictions):
        raise ValueError("oracle and global prediction keys do not match")
    return oracle, global_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = (args.output or repo / "experiment_outcome/linguistic_steering_improvements/oracle_class_aware/balanced_alpha5/analysis").resolve()
    output.mkdir(parents=True, exist_ok=True)
    dictionary = cmudict.dict()
    oracle, global_predictions = load_predictions(repo)
    phone_stats = Counter()
    category_stats = Counter()
    manual_stats = Counter()
    rows = []
    for audio_path, oracle_row in sorted(oracle.items()):
        audio = Path(audio_path)
        reference = oracle_row["reference"]
        reference_phones = pa.canonical(audio.parents[1] / "textgrid" / f"{audio.stem}.TextGrid")
        hypotheses = {
            "baseline": oracle_row["baseline_hypothesis"],
            "global": global_predictions[audio_path]["steered_hypothesis"],
            "oracle": oracle_row["steered_hypothesis"],
        }
        row = {
            "accent": oracle_row["accent"],
            "fold": oracle_row["fold"],
            "speaker_id": oracle_row["speaker_id"],
            "sentence_id": oracle_row["sentence_id"],
            "audio_path": audio_path,
            "reference": reference,
            "ref_words": len(pa.norm_text(reference).split()),
            "ref_chars": len(pa.norm_text(reference).replace(" ", "")),
            "ref_phones": len(reference_phones),
        }
        for system, hypothesis in hypotheses.items():
            hypothesis_phones, _, _ = pa.text_phones(hypothesis, dictionary)
            alignment = pa.align(reference_phones, hypothesis_phones)
            operations = Counter(item[2] for item in alignment)
            row.update({
                f"{system}_hypothesis": hypothesis,
                f"{system}_word_errors": pa.word_errors(reference, hypothesis),
                f"{system}_char_errors": pa.char_errors(reference, hypothesis),
                f"{system}_phone_errors": operations["substitution"] + operations["deletion"] + operations["insertion"],
                f"{system}_exact": pa.norm_text(reference) == pa.norm_text(hypothesis),
            })
            for ref_phone, _, operation in alignment:
                if ref_phone == "<INS>":
                    continue
                phone_stats[(row["accent"], system, ref_phone, operation)] += 1
                for dimension, category in pa.dimensions(ref_phone):
                    category_stats[(row["accent"], system, dimension, category, operation)] += 1
        annotation = audio.parents[1] / "annotation" / f"{audio.stem}.TextGrid"
        if annotation.exists():
            manual_reference, events = pa.manual(annotation)
            reference_events = [event for event in events if event["event_type"] != "addition" and event["canonical"] not in pa.SIL]
            for system, hypothesis in hypotheses.items():
                hypothesis_phones, _, _ = pa.text_phones(hypothesis, dictionary)
                position = 0
                for ref_phone, _, operation in pa.align(manual_reference, hypothesis_phones):
                    if ref_phone == "<INS>":
                        continue
                    event = reference_events[position]
                    position += 1
                    manual_stats[(row["accent"], system, event["event_type"], "correct" if operation == "correct" else "error")] += 1
        rows.append(row)
    with (output / "per_utterance.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    scopes = {"overall": rows}
    scopes.update({accent: [row for row in rows if row["accent"] == accent] for accent in pa.ACCENTS})
    for speaker in sorted({row["speaker_id"] for row in rows}):
        scopes[f"speaker:{speaker}"] = [row for row in rows if row["speaker_id"] == speaker]
    summaries = [summarize(scope_rows, scope, system) for scope, scope_rows in scopes.items() for system in SYSTEMS]
    write_csv(output / "system_summary.csv", summaries)
    write_csv(output / "per_accent_summary.csv", [row for row in summaries if row["scope"] in pa.ACCENTS])
    write_csv(output / "per_speaker_summary.csv", [row for row in summaries if row["scope"].startswith("speaker:")])

    paired = []
    for scope, scope_rows in scopes.items():
        for candidate, reference in (("global", "baseline"), ("oracle", "baseline"), ("oracle", "global")):
            c = summarize(scope_rows, scope, candidate)
            r = summarize(scope_rows, scope, reference)
            paired.append({
                "scope": scope,
                "candidate": candidate,
                "reference": reference,
                "utterances": len(scope_rows),
                "wer_delta_pp": c["corpus_wer"] - r["corpus_wer"],
                "wer_delta_95ci_low": bootstrap(scope_rows, candidate, reference, "word", args.bootstrap, args.seed)[0],
                "wer_delta_95ci_high": bootstrap(scope_rows, candidate, reference, "word", args.bootstrap, args.seed)[1],
                "per_delta_pp": c["per"] - r["per"],
                "per_delta_95ci_low": bootstrap(scope_rows, candidate, reference, "phone", args.bootstrap, args.seed + 1)[0],
                "per_delta_95ci_high": bootstrap(scope_rows, candidate, reference, "phone", args.bootstrap, args.seed + 1)[1],
                "improved_utterances": sum(row[f"{candidate}_word_errors"] < row[f"{reference}_word_errors"] for row in scope_rows),
                "unchanged_utterances": sum(row[f"{candidate}_word_errors"] == row[f"{reference}_word_errors"] for row in scope_rows),
                "degraded_utterances": sum(row[f"{candidate}_word_errors"] > row[f"{reference}_word_errors"] for row in scope_rows),
            })
    write_csv(output / "paired_comparisons.csv", paired)

    phone_rows = []
    for accent, system, phone in sorted({key[:3] for key in phone_stats}):
        counts = {operation: phone_stats[(accent, system, phone, operation)] for operation in ("correct", "substitution", "deletion")}
        total = sum(counts.values())
        phone_rows.append({"accent": accent, "system": system, "phone": phone, "reference_count": total, **counts,
                           "error_rate": (counts["substitution"] + counts["deletion"]) / total})
    write_csv(output / "phone_error_rates.csv", phone_rows)
    requested = {("hindi", "TH"), ("hindi", "F"), ("spanish", "CH"), ("spanish", "AW")}
    write_csv(output / "requested_phone_cases.csv", [row for row in phone_rows if (row["accent"], row["phone"]) in requested])

    category_rows = []
    for accent, system, dimension, category in sorted({key[:4] for key in category_stats}):
        counts = {operation: category_stats[(accent, system, dimension, category, operation)] for operation in ("correct", "substitution", "deletion")}
        total = sum(counts.values())
        category_rows.append({"accent": accent, "system": system, "dimension": dimension, "category": category,
                              "reference_count": total, **counts,
                              "error_rate": (counts["substitution"] + counts["deletion"]) / total})
    write_csv(output / "articulatory_categories.csv", category_rows)

    manual_rows = []
    for accent, system, status in sorted({key[:3] for key in manual_stats}):
        correct = manual_stats[(accent, system, status, "correct")]
        error = manual_stats[(accent, system, status, "error")]
        manual_rows.append({"accent": accent, "system": system, "manual_status": status,
                            "reference_phones": correct + error, "asr_phone_correct": correct,
                            "asr_phone_errors": error, "asr_phone_error_rate": error / (correct + error)})
    write_csv(output / "manual_annotation_asr_accuracy.csv", manual_rows)

    payload = {"subset": "balanced frozen 600-utterance pilot", "oracle_assisted": True,
               "systems": SYSTEMS, "system_summary": summaries,
               "paired_comparisons": paired, "bootstrap_replicates": args.bootstrap, "bootstrap_seed": args.seed}
    (output / "summary.json").write_text(json.dumps(payload, indent=2))
    overall = [row for row in summaries if row["scope"] == "overall"]
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
