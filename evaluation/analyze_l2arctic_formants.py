#!/usr/bin/env python3
"""Extract descriptive F1/F2 measurements from aligned L2-ARCTIC vowels.

These measurements characterize the recorded speech. They are not adaptation
metrics: activation steering and LoRA change ASR inference, not the waveform.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ACCENTS = ("arabic", "hindi", "spanish")
VOWELS = {"IY", "IH", "EY", "EH", "AE", "AH", "ER", "UW", "UH", "OW", "AO", "AA"}
SELECTED = ("IY", "IH", "EH", "AE", "AA", "UW")


def phone_intervals(path: Path):
    text = path.read_text(errors="replace")
    start = text.find('name = "phones"')
    if start < 0:
        raise ValueError(f"phones tier missing: {path}")
    block = text[start:]
    nxt = re.search(r"\n\s*item \[\d+\]:", block[1:])
    if nxt:
        block = block[: nxt.start() + 1]
    pattern = re.compile(
        r'intervals \[\d+\]:\s*\n\s*xmin = ([0-9.eE+-]+)\s*\n'
        r'\s*xmax = ([0-9.eE+-]+)\s*\n\s*text = "(.*?)"',
        re.S,
    )
    return [(float(m.group(1)), float(m.group(2)), m.group(3)) for m in pattern.finditer(block)]


def normalize_phone(label: str):
    raw = label.strip().upper().split(",", 1)[0]
    stress_match = re.search(r"([012])", raw)
    stress = int(stress_match.group(1)) if stress_match else -1
    phone = re.sub(r"[0-9*]", "", raw)
    return phone, stress


def formants(segment: np.ndarray, source_sr: int, target_sr: int = 16000):
    """Return an LPC F1/F2 estimate from the middle of one vowel interval."""
    if segment.ndim > 1:
        segment = segment.mean(axis=1)
    segment = segment.astype(np.float64, copy=False)
    if source_sr != target_sr:
        segment = librosa.resample(segment, orig_sr=source_sr, target_sr=target_sr)
    # Use at most the central 80 ms, avoiding transition-heavy vowel edges.
    width = min(len(segment), int(0.080 * target_sr))
    if width < int(0.040 * target_sr):
        return None, "too_short"
    start = (len(segment) - width) // 2
    frame = segment[start : start + width]
    frame = frame - np.mean(frame)
    rms = float(np.sqrt(np.mean(frame * frame)))
    if not np.isfinite(rms) or rms < 1e-5:
        return None, "low_energy"
    frame = np.append(frame[0], frame[1:] - 0.97 * frame[:-1])
    frame *= np.hamming(len(frame))
    try:
        coeff = librosa.lpc(frame, order=14)
        roots = np.roots(coeff)
    except (FloatingPointError, np.linalg.LinAlgError, ValueError):
        return None, "lpc_failure"
    roots = roots[np.imag(roots) > 0]
    freqs = np.angle(roots) * target_sr / (2 * np.pi)
    bandwidths = -0.5 * target_sr / np.pi * np.log(np.abs(roots))
    candidates = sorted(
        (float(f), float(b))
        for f, b in zip(freqs, bandwidths)
        if np.isfinite(f) and np.isfinite(b) and 90 < f < 5000 and 0 < b < 800
    )
    f1s = [f for f, _ in candidates if 150 <= f <= 1200]
    if not f1s:
        return None, "no_f1"
    f1 = f1s[0]
    f2s = [f for f, _ in candidates if 500 <= f <= 3500 and f >= f1 + 200]
    if not f2s:
        return None, "no_f2"
    return (f1, f2s[0], rms), "ok"


def write_csv(path: Path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    output = []
    for group, values in sorted(groups.items()):
        f1 = np.array([x["f1_hz"] for x in values])
        f2 = np.array([x["f2_hz"] for x in values])
        z1 = np.array([x["f1_lobanov_z"] for x in values])
        z2 = np.array([x["f2_lobanov_z"] for x in values])
        output.append(
            {
                **dict(zip(keys, group)),
                "tokens": len(values),
                "speakers": len({x["speaker_id"] for x in values}),
                "f1_median_hz": float(np.median(f1)),
                "f1_q25_hz": float(np.quantile(f1, 0.25)),
                "f1_q75_hz": float(np.quantile(f1, 0.75)),
                "f2_median_hz": float(np.median(f2)),
                "f2_q25_hz": float(np.quantile(f2, 0.25)),
                "f2_q75_hz": float(np.quantile(f2, 0.75)),
                "f1_lobanov_mean_z": float(np.mean(z1)),
                "f2_lobanov_mean_z": float(np.mean(z2)),
            }
        )
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = (args.output or repo / "experiment_outcome/extended_analysis_l2arctic/formants").resolve()
    output.mkdir(parents=True, exist_ok=True)

    splits = json.loads((repo / "finetune/data/l2arctic_strict_aligned_splits.json").read_text())["accents"]
    utterances = {}
    for accent in ACCENTS:
        for fold in range(1, 5):
            for item in splits[f"{accent}/leave_both_fold{fold}"]["test"]:
                utterances[item["audio"]] = (accent, item["speaker_id"], f"leave_both_fold{fold}")
    assert len(utterances) == 3762

    rows = []
    failures = Counter()
    attempted = Counter()
    for index, (audio_path, (accent, speaker, fold)) in enumerate(sorted(utterances.items()), 1):
        audio_path = Path(audio_path)
        audio, sr = sf.read(audio_path, always_2d=False)
        grid = audio_path.parents[1] / "textgrid" / f"{audio_path.stem}.TextGrid"
        for token_index, (xmin, xmax, label) in enumerate(phone_intervals(grid)):
            phone, stress = normalize_phone(label)
            if phone not in VOWELS:
                continue
            attempted[(accent, phone)] += 1
            lo = max(0, int(round(xmin * sr)))
            hi = min(len(audio), int(round(xmax * sr)))
            result, status = formants(audio[lo:hi], sr)
            if result is None:
                failures[(accent, phone, status)] += 1
                continue
            f1, f2, rms = result
            rows.append(
                {
                    "accent": accent,
                    "speaker_id": speaker,
                    "fold": fold,
                    "audio_path": str(audio_path),
                    "token_index": token_index,
                    "phone": phone,
                    "stress": stress,
                    "xmin": xmin,
                    "xmax": xmax,
                    "duration_s": xmax - xmin,
                    "f1_hz": f1,
                    "f2_hz": f2,
                    "rms": rms,
                }
            )
        if index % 500 == 0:
            print(f"processed {index}/3762 utterances; retained {len(rows)} vowel tokens", flush=True)

    # Lobanov-style within-speaker normalization reduces vocal-tract-size effects.
    by_speaker = defaultdict(list)
    for row in rows:
        by_speaker[row["speaker_id"]].append(row)
    for values in by_speaker.values():
        f1 = np.array([x["f1_hz"] for x in values])
        f2 = np.array([x["f2_hz"] for x in values])
        f1_mean, f2_mean = np.mean(f1), np.mean(f2)
        f1_sd, f2_sd = np.std(f1, ddof=1), np.std(f2, ddof=1)
        for row in values:
            row["f1_lobanov_z"] = (row["f1_hz"] - f1_mean) / f1_sd
            row["f2_lobanov_z"] = (row["f2_hz"] - f2_mean) / f2_sd

    write_csv(output / "formant_tokens.csv", rows)
    summaries = summarize(rows, ("accent", "phone"))
    write_csv(output / "accent_vowel_formants.csv", summaries)
    selected = [row for row in summaries if row["phone"] in SELECTED]
    write_csv(output / "selected_vowel_formants.csv", selected)
    failure_rows = [
        {"accent": a, "phone": p, "reason": reason, "count": count}
        for (a, p, reason), count in sorted(failures.items())
    ]
    write_csv(output / "extraction_failures.csv", failure_rows)

    attempted_total = sum(attempted.values())
    retained_total = len(rows)
    lines = [
        "# L2-ARCTIC Acoustic Vowel Analysis",
        "",
        "This is a descriptive analysis of the recorded test speech. Activation steering and LoRA do not alter the waveform, so F1/F2 cannot be interpreted as an adaptation gain.",
        "",
        "Formants were estimated from the central up-to-80 ms of each forced-aligned monophthong using pre-emphasis and 14th-order LPC at 16 kHz. Tokens failing duration, energy, LPC, bandwidth, or plausible-range checks were excluded. Raw Hz and within-speaker Lobanov-style z-scores are both saved.",
        "",
        f"Coverage: {retained_total:,}/{attempted_total:,} vowel tokens retained ({100*retained_total/attempted_total:.2f}%) from 3,762 utterances and {len(by_speaker)} speakers.",
        "",
        "## Selected vowels",
        "",
        "| Accent | Vowel | Tokens | Speakers | F1 median [IQR] Hz | F2 median [IQR] Hz | F1 z | F2 z |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in selected:
        lines.append(
            f"| {row['accent'].title()} | {row['phone']} | {row['tokens']} | {row['speakers']} | "
            f"{row['f1_median_hz']:.0f} [{row['f1_q25_hz']:.0f}, {row['f1_q75_hz']:.0f}] | "
            f"{row['f2_median_hz']:.0f} [{row['f2_q25_hz']:.0f}, {row['f2_q75_hz']:.0f}] | "
            f"{row['f1_lobanov_mean_z']:+.3f} | {row['f2_lobanov_mean_z']:+.3f} |"
        )
    lines += [
        "",
        "## Saved files",
        "",
        "- `formant_tokens.csv`: accepted token-level measurements.",
        "- `accent_vowel_formants.csv`: all monophthong summaries by accent.",
        "- `selected_vowel_formants.csv`: compact table for IY, IH, EH, AE, AA, and UW.",
        "- `extraction_failures.csv`: excluded-token counts by reason.",
        "",
        "## Interpretation limits",
        "",
        "Forced alignments may be imperfect on accented speech, LPC has speaker- and pitch-dependent errors, and these are unbalanced observational aggregates rather than causal accent contrasts. Use the normalized values and token distributions alongside raw medians.",
        "",
    ]
    (output / "FORMANT_REPORT.md").write_text("\n".join(lines))
    (output / "summary.json").write_text(
        json.dumps(
            {
                "utterances": len(utterances),
                "speakers": len(by_speaker),
                "attempted_vowel_tokens": attempted_total,
                "retained_vowel_tokens": retained_total,
                "retention_percent": 100 * retained_total / attempted_total,
                "method": "central <=80 ms, pre-emphasis 0.97, LPC order 14 at 16 kHz",
                "selected_vowels": list(SELECTED),
            },
            indent=2,
        )
    )
    print(f"wrote {retained_total:,} formant tokens to {output}")


if __name__ == "__main__":
    main()
