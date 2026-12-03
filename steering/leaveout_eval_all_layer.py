#!/usr/bin/env python3
"""
Leave-out steering evaluation: all-layer simultaneous injection.

Key differences from leaveout_eval_single_sweep.py:
- All 32 layers injected simultaneously (not per-layer sweep)
- normalize_shift=False: use raw mean shift vectors (preserve layer-wise magnitude)
- normalize=True: rescale hidden state back to original norm after injection
- Alpha sweep around smaller values appropriate for raw shift

Output format is compatible with run_leaveout.py --aggregate.

Usage:
    python leaveout_eval_all_layer.py \
        --splits ../../experiment_outcome/leaveout_vctk/splits.json \
        --dataset ../../data/vctk_locate_dataset.json \
        --accent scottish \
        --split-name leave_both \
        --split-dir ../../experiment_outcome/leaveout_vctk/all_layer/scottish/leave_both \
        --target-samples 200
"""

import argparse
import json
import logging
import random
import string
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import jiwer
import librosa
import numpy as np
import torch
from scipy import stats as sp_stats
from tqdm import tqdm
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("leaveout_eval_all_layer")

PROMPT_TEMPLATE = "<|audio_bos|><|AUDIO|><|audio_eos|>Identify the words spoken by the speaker and transcribe:"
MODEL_NAME = "Qwen/Qwen2-Audio-7B"
SAMPLE_RATE = 16000
N_LAYERS = 32
DEFAULT_ALPHAS = [0.01, 0.05, 0.1, 0.5, 1.0]


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def compute_wer_single(reference: str, hypothesis: str) -> float:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return jiwer.wer(ref, hyp)


def stratified_sample_wer_positive(items_with_wer: list, n: int, rng: random.Random) -> list:
    if len(items_with_wer) <= n:
        return list(items_with_wer)

    bins = {"low": [], "mid": [], "high": []}
    for item in items_with_wer:
        w = item["wer"]
        if w <= 0.33:
            bins["low"].append(item)
        elif w <= 0.66:
            bins["mid"].append(item)
        else:
            bins["high"].append(item)

    total = len(items_with_wer)
    selected = []
    remaining_n = n

    for bin_name in ["low", "mid", "high"]:
        pool = bins[bin_name]
        if not pool:
            continue
        quota = max(1, round(n * len(pool) / total))
        quota = min(quota, len(pool), remaining_n)
        selected.extend(rng.sample(pool, quota))
        remaining_n -= quota

    if remaining_n > 0:
        already = set(id(x) for x in selected)
        leftover = [x for x in items_with_wer if id(x) not in already]
        selected.extend(rng.sample(leftover, min(remaining_n, len(leftover))))

    return selected[:n]


class LeaveoutEvaluatorV3:
    def __init__(self, split_data: dict, dataset: dict, accent_key: str,
                 split_dir: Path, target_samples: int,
                 alphas: List[float] = None,
                 normalize: bool = True, normalize_shift: bool = False,
                 exclude_layers: List[int] = None):
        self.split_data = split_data
        self.dataset = dataset
        self.accent_key = accent_key
        self.split_dir = split_dir
        self.target_samples = target_samples
        self.alphas = alphas or DEFAULT_ALPHAS
        self.normalize = normalize
        self.normalize_shift = normalize_shift
        self.exclude_layers = set(exclude_layers or [])
        self.rng = random.Random(1234)

        random.seed(1234)
        np.random.seed(1234)
        torch.manual_seed(1234)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(1234)

        self.split_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(self.split_dir / "eval.log", mode="w")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(fh)

    def _load_model(self):
        logger.info(f"Loading model: {MODEL_NAME}")
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            MODEL_NAME, torch_dtype=torch.bfloat16, device_map="cuda:0",
            trust_remote_code=True,
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer
        self.device = next(self.model.parameters()).device
        logger.info("Model loaded.")

    def _load_mean_shift_vectors(self):
        ms_dir = self.split_dir / "mean_shift_vectors"
        if not ms_dir.exists():
            raise FileNotFoundError(f"Mean shift dir not found: {ms_dir}")

        self.mean_shifts: Dict[str, np.ndarray] = {}
        for npy in sorted(ms_dir.glob("*.npy")):
            parts = npy.stem.split("_")
            if len(parts) >= 4 and parts[:3] == ["audio", "tower", "layers"]:
                layer_name = f"audio_tower.layers.{parts[3]}"
            else:
                layer_name = npy.stem.replace("_", ".")
            self.mean_shifts[layer_name] = np.load(npy)
        logger.info(f"Loaded {len(self.mean_shifts)} mean shift vectors from {ms_dir}")

    def _load_test_data(self) -> list:
        split = self.split_data

        if "test_items" in split:
            items = split["test_items"]
            logger.info(f"Test source: test_items ({len(items)} items)")
            return items

        pair_ids = set(split["test_pair_ids"])
        items = []
        for sid, sdata in self.dataset["sentences"].items():
            for p in sdata["pairs"]:
                if p["pair_id"] in pair_ids:
                    items.append({
                        "audio_path": p["accent"]["audio_path"],
                        "text": sdata["text"],
                        "speaker_id": p["accent"]["speaker_id"],
                        "sentence_id": sid,
                    })
        seen = set()
        unique = []
        for item in items:
            if item["audio_path"] not in seen:
                seen.add(item["audio_path"])
                unique.append(item)
        logger.info(f"Test source: test_pair_ids ({len(split['test_pair_ids'])} pairs → "
                    f"{len(unique)} unique audios)")
        return unique

    def _generate(self, audio_path: str) -> str:
        audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE)
        inputs = self.processor(
            text=[PROMPT_TEMPLATE], audio=[audio], sampling_rate=SAMPLE_RATE,
            return_tensors="pt", padding=True,
        )
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                  for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=50, do_sample=False, num_beams=1,
            )
        decoded = self.tokenizer.decode(out[0, input_len:], skip_special_tokens=True).strip()
        if decoded.startswith("- "):
            decoded = decoded[2:].strip()
        elif decoded.startswith("-"):
            decoded = decoded[1:].strip()
        return decoded

    def _get_layer_module(self, layer_name: str):
        parts = layer_name.split(".")
        mod = self.model
        for p in parts:
            mod = mod[int(p)] if p.isdigit() else getattr(mod, p)
        return mod

    def _generate_with_steering(self, audio_path: str, layers: List[str], alpha: float) -> str:
        """Generate with steering hooks on all specified layers simultaneously."""
        handles = []

        for layer_name in layers:
            vec = self.mean_shifts.get(layer_name)
            if vec is None:
                continue

            shift_t = torch.from_numpy(vec).float().to(self.device)
            if self.normalize_shift:
                shift_t = shift_t / shift_t.norm().clamp(min=1e-8)
            module = self._get_layer_module(layer_name)

            def make_hook(shift, a, do_norm):
                def hook_fn(mod, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    h_f = h.float()
                    h_patched = h_f + a * shift
                    if do_norm:
                        orig_norm = h_f.norm(dim=-1, keepdim=True)
                        new_norm = h_patched.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                        h_patched = h_patched * (orig_norm / new_norm)
                    h_patched = h_patched.to(h.dtype)
                    return (h_patched,) + out[1:] if isinstance(out, tuple) else h_patched
                return hook_fn

            h = module.register_forward_hook(make_hook(shift_t, alpha, self.normalize))
            handles.append(h)

        try:
            result = self._generate(audio_path)
        finally:
            for h in handles:
                h.remove()
        return result

    def run(self):
        self._load_model()
        self._load_mean_shift_vectors()
        test_items = self._load_test_data()

        condition = self.split_data["condition"]
        held_out = self.split_data.get("held_out_speakers", [])

        steer_layers = [f"audio_tower.layers.{i}" for i in range(N_LAYERS)
                        if f"audio_tower.layers.{i}" in self.mean_shifts
                        and i not in self.exclude_layers]

        logger.info("=" * 70)
        logger.info(f"LeaveoutEval V3: all-layer injection, paper-aligned norm")
        logger.info(f"Condition: {condition}, held_out: {held_out}")
        logger.info(f"Alphas: {self.alphas}")
        logger.info(f"Layers: {len(steer_layers)} (all injected simultaneously)")
        if self.exclude_layers:
            logger.info(f"Excluded layers: {sorted(self.exclude_layers)}")
        logger.info(f"normalize={self.normalize}, normalize_shift={self.normalize_shift}")
        logger.info(f"Target samples: {self.target_samples}")
        logger.info("=" * 70)

        MAX_BASELINE_POOL = 400
        if len(test_items) > MAX_BASELINE_POOL:
            test_items = self.rng.sample(test_items, MAX_BASELINE_POOL)
            logger.info(f"Pre-sampled baseline pool to {MAX_BASELINE_POOL}")

        # Phase 1: baseline
        logger.info(f"Computing baseline on {len(test_items)} items...")
        baselines = []
        for item in tqdm(test_items, desc="Baseline"):
            try:
                trans = self._generate(item["audio_path"])
                wer = compute_wer_single(item["text"], trans)
                baselines.append({
                    "audio_path": item["audio_path"],
                    "text": item["text"],
                    "speaker_id": item["speaker_id"],
                    "sentence_id": item["sentence_id"],
                    "transcription": trans,
                    "wer": wer,
                })
            except Exception as e:
                logger.warning(f"Baseline failed on {item['audio_path']}: {e}")

        wer0 = [b for b in baselines if b["wer"] == 0.0]
        wer_pos = [b for b in baselines if b["wer"] > 0.0]
        logger.info(f"Baseline done: {len(baselines)} total, "
                    f"{len(wer0)} WER=0, {len(wer_pos)} WER>0")

        # Phase 2: sampling (identical to v1)
        target = self.target_samples
        if target == 0:
            selected_wer_pos = wer_pos
            n_match = min(len(wer_pos), len(wer0))
            selected_wer0 = self.rng.sample(wer0, n_match) if n_match < len(wer0) else wer0
            logger.info(f"Match mode: {len(selected_wer_pos)} WER>0 + "
                        f"{len(selected_wer0)} WER=0 (matched)")
        elif len(baselines) <= target:
            selected_wer0 = wer0
            selected_wer_pos = wer_pos
            logger.info(f"Total items ({len(baselines)}) <= target ({target}), using all")
        else:
            half = target // 2
            n_pos = min(half, len(wer_pos))
            n_zero = min(half, len(wer0))
            if n_pos < half:
                n_zero = min(target - n_pos, len(wer0))
            elif n_zero < half:
                n_pos = min(target - n_zero, len(wer_pos))

            selected_wer_pos = stratified_sample_wer_positive(wer_pos, n_pos, self.rng)
            selected_wer0 = self.rng.sample(wer0, n_zero) if n_zero <= len(wer0) else wer0
            logger.info(f"Balanced sampling: {len(selected_wer0)} WER=0 + "
                        f"{len(selected_wer_pos)} WER>0 = "
                        f"{len(selected_wer0) + len(selected_wer_pos)}")

        if selected_wer_pos:
            wers = [b["wer"] for b in selected_wer_pos]
            bins = {"low (0,0.33]": 0, "mid (0.33,0.66]": 0, "high (0.66,1.0]": 0}
            for w in wers:
                if w <= 0.33:
                    bins["low (0,0.33]"] += 1
                elif w <= 0.66:
                    bins["mid (0.33,0.66]"] += 1
                else:
                    bins["high (0.66,1.0]"] += 1
            logger.info(f"WER>0 distribution: {bins}")
            logger.info(f"WER>0 stats: mean={np.mean(wers):.3f}, "
                        f"median={np.median(wers):.3f}, min={min(wers):.3f}, max={max(wers):.3f}")

        all_selected = selected_wer0 + selected_wer_pos

        if not all_selected:
            logger.warning("No samples selected. Saving empty results.")
            self._save_results(all_selected, {}, steer_layers)
            return

        # Phase 3: steered eval — all layers injected at once, sweep alphas only
        logger.info(f"Steered eval: {len(all_selected)} items × {len(self.alphas)} alphas "
                    f"(all {len(steer_layers)} layers per pass)")

        results_grid = {}
        excluded_str = f"_excl{','.join(str(x) for x in sorted(self.exclude_layers))}" if self.exclude_layers else ""
        layer_indices = [int(l.split(".")[-1]) for l in steer_layers]
        tag = f"L{min(layer_indices)}-{max(layer_indices)}{excluded_str}"

        for alpha in self.alphas:
            logger.info(f"\nAlpha = {alpha}")
            results_grid[alpha] = {}
            per_sample = []

            for b in tqdm(all_selected, desc=f"a={alpha} ALL", leave=False):
                try:
                    steered_trans = self._generate_with_steering(
                        b["audio_path"], steer_layers, alpha
                    )
                    steered_wer = compute_wer_single(b["text"], steered_trans)
                    delta = steered_wer - b["wer"]
                    per_sample.append({
                        "audio_path": b["audio_path"],
                        "speaker_id": b["speaker_id"],
                        "sentence_id": b["sentence_id"],
                        "reference": b["text"],
                        "baseline_transcription": b["transcription"],
                        "steered_transcription": steered_trans,
                        "baseline_wer": round(float(b["wer"]), 4),
                        "steered_wer": round(float(steered_wer), 4),
                        "delta_wer": round(float(delta), 4),
                    })
                except Exception as e:
                    logger.warning(f"Failed a={alpha} ALL: {e}")

            bl_arr = np.array([s["baseline_wer"] for s in per_sample])
            st_arr = np.array([s["steered_wer"] for s in per_sample])
            delta_arr = st_arr - bl_arr

            if len(delta_arr) > 1:
                t_stat, p_val = sp_stats.ttest_rel(st_arr.tolist(), bl_arr.tolist())
            else:
                t_stat, p_val = 0.0, 1.0

            improved = int(np.sum(delta_arr < 0))
            degraded = int(np.sum(delta_arr > 0))
            unchanged = int(np.sum(delta_arr == 0))

            summary = {
                "layer": tag, "alpha": alpha,
                "n_samples": len(per_sample),
                "baseline_wer_mean": round(float(bl_arr.mean()), 4),
                "steered_wer_mean": round(float(st_arr.mean()), 4),
                "delta_wer_mean": round(float(delta_arr.mean()), 4),
                "delta_wer_std": round(float(delta_arr.std()), 4),
                "improved": improved, "degraded": degraded, "unchanged": unchanged,
                "p_value": round(float(p_val), 6),
                "t_statistic": round(float(t_stat), 4),
            }
            results_grid[alpha][tag] = {
                "summary": summary, "per_sample": per_sample,
            }

            logger.info(
                f"  a={alpha} ALL({len(steer_layers)}L): "
                f"{summary['baseline_wer_mean']:.4f}->{summary['steered_wer_mean']:.4f} "
                f"(Δ={summary['delta_wer_mean']:+.4f}, "
                f"+{improved}/-{degraded}/={unchanged}, p={summary['p_value']:.4f})"
            )

        self._save_results(all_selected, results_grid, steer_layers)

    def _save_results(self, all_selected, results_grid, steer_layers):
        bl_all = np.array([b["wer"] for b in all_selected]) if all_selected else np.array([])
        n_wer0 = sum(1 for b in all_selected if b["wer"] == 0.0)
        n_wer_pos = sum(1 for b in all_selected if b["wer"] > 0.0)

        best_delta = float("inf")
        best_combo = None
        all_summaries = []
        for alpha in self.alphas:
            for key, data in results_grid.get(alpha, {}).items():
                s = data["summary"]
                all_summaries.append(s)
                if s["delta_wer_mean"] < best_delta:
                    best_delta = s["delta_wer_mean"]
                    best_combo = (s["layer"], alpha)

        ranked = sorted(all_summaries, key=lambda x: x["delta_wer_mean"])

        logger.info("\n" + "=" * 70)
        logger.info("RANKING by ΔWER")
        for i, s in enumerate(ranked, 1):
            sig = "*" if s["p_value"] < 0.05 else ""
            logger.info(
                f"  {i:2d}. {s['layer']} a={s['alpha']:<5}  "
                f"ΔWER={s['delta_wer_mean']:+.4f}{sig}  "
                f"({s['baseline_wer_mean']:.4f}->{s['steered_wer_mean']:.4f})  "
                f"+{s['improved']}/-{s['degraded']}/={s['unchanged']}"
            )

        matrix = {}
        for key in set(k for a in self.alphas for k in results_grid.get(a, {})):
            row = {}
            for alpha in self.alphas:
                data = results_grid.get(alpha, {}).get(key)
                row[str(alpha)] = data["summary"]["delta_wer_mean"] if data else None
            matrix[key] = row

        summary_out = {
            "metadata": {
                "condition": self.split_data["condition"],
                "accent": self.accent_key,
                "held_out_speakers": self.split_data.get("held_out_speakers", []),
                "timestamp": datetime.now().isoformat(),
                "alphas": self.alphas,
                "n_total_selected": len(all_selected),
                "n_wer0": n_wer0,
                "n_wer_positive": n_wer_pos,
                "target_samples": self.target_samples,
                "version": "v3",
                "inject_mode": "all_layers",
                "normalize": self.normalize,
                "normalize_shift": self.normalize_shift,
                "exclude_layers": sorted(self.exclude_layers),
                "n_layers_injected": len(steer_layers),
            },
            "baseline": {
                "all_mean_wer": round(float(bl_all.mean()), 4) if len(bl_all) > 0 else None,
            },
            "best": {
                "layer": best_combo[0] if best_combo else None,
                "alpha": best_combo[1] if best_combo else None,
                "delta_wer": round(best_delta, 4) if best_combo else None,
            },
            "delta_wer_matrix": matrix,
            "ranking": [
                {k: s[k] for k in ["layer", "alpha", "delta_wer_mean", "steered_wer_mean",
                                     "improved", "degraded", "unchanged", "p_value"]}
                for s in ranked
            ],
        }

        with open(self.split_dir / "summary.json", "w") as f:
            json.dump(summary_out, f, indent=2)

        full = {"metadata": summary_out["metadata"], "baseline": summary_out["baseline"],
                "baseline_details": [
                    {"audio_path": b["audio_path"], "speaker_id": b["speaker_id"],
                     "sentence_id": b["sentence_id"], "reference": b["text"],
                     "transcription": b["transcription"], "wer": round(float(b["wer"]), 4)}
                    for b in all_selected
                ],
                "by_alpha": {}}
        for alpha in self.alphas:
            alpha_data = {}
            for key, data in results_grid.get(alpha, {}).items():
                alpha_data[key] = data["per_sample"]
            full["by_alpha"][str(alpha)] = alpha_data

        with open(self.split_dir / "results.json", "w") as f:
            json.dump(full, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved summary.json and results.json to {self.split_dir}")


def main():
    parser = argparse.ArgumentParser(description="Leave-out Steering Evaluation V3")
    parser.add_argument("--splits", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--accent", required=True, type=str)
    parser.add_argument("--split-name", required=True)
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--target-samples", type=int, default=200)
    parser.add_argument("--alphas", type=str, default=None,
                        help="Comma-separated alphas (default: 0.1,0.25,0.5,1.0)")
    parser.add_argument("--no-normalize", action="store_true",
                        help="Disable post-injection norm rescaling (default: enabled)")
    parser.add_argument("--normalize-shift", action="store_true",
                        help="Normalize shift to unit norm before injection (default: disabled)")
    parser.add_argument("--exclude-layers", type=str, default=None,
                        help="Comma-separated layer indices to exclude (e.g. '30,31')")
    args = parser.parse_args()

    with open(args.splits) as f:
        splits = json.load(f)
    with open(args.dataset) as f:
        dataset = json.load(f)

    split_data = splits[args.accent][args.split_name]

    alphas = [float(x) for x in args.alphas.split(",")] if args.alphas else None
    exclude_layers = [int(x) for x in args.exclude_layers.split(",")] if args.exclude_layers else None

    evaluator = LeaveoutEvaluatorV3(
        split_data=split_data,
        dataset=dataset,
        accent_key=args.accent,
        split_dir=Path(args.split_dir).resolve(),
        target_samples=args.target_samples,
        alphas=alphas,
        normalize=not args.no_normalize,
        normalize_shift=args.normalize_shift,
        exclude_layers=exclude_layers,
    )
    evaluator.run()


if __name__ == "__main__":
    main()
