#!/usr/bin/env python3
"""Deployable confidence-gated phonetic residual steering (strict protocol).

Novel method: class posteriors are predicted from unmodified layer-18 audio
states using a lightweight logistic classifier fit only on permitted paired
training activations.  A confidence gate interpolates from global steering to
the predicted class direction:

    d_t = d_global + lambda * g_t * (sum_c p(c|H_t)d_c - d_global)

No test transcript, TextGrid, reference phone, or forced alignment is used at
inference.  For each fold, classifier fitting, vector formation, and tuning
all exclude both validation sentences and the final held-out test speaker.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

import compute_l2arctic_mean_shifts as ms
import evaluate_l2arctic_global_steering as ge
from compute_l2arctic_class_shifts import CLASSES, LAYER
from evaluate_l2arctic_adaptive_alpha import (
    ACCENTS, FOLDS, DEFAULT_STRICT, atomic_json, atomic_npy, baseline_test_rows,
    candidate_counts, full_metrics, read_json, row_from_split, steering_fold, strict_key,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "experiment_outcome/final_project/confidence_residual"
CLASS_ROOT = ROOT / "experiment_outcome/linguistic_steering_improvements/oracle_class_aware"

# The first condition is the exact deployable global reference.  Held-out
# development calibration supports temperature 1, so only residual strength
# is swept; this limits selection variance and compute.
CONFIGS = (
    ("global_l18_a5", 5.0, 0.0, 1.0),
    ("residual_l025_t10", 5.0, 0.25, 1.0),
    ("residual_l050_t10", 5.0, 0.50, 1.0),
    ("residual_l075_t10", 5.0, 0.75, 1.0),
)
CONFIG_BY_NAME = {
    name: {"name": name, "alpha": alpha, "lambda": lam, "temperature": temp,
           "class_information": "predicted_from_unmodified_hidden_states"}
    for name, alpha, lam, temp in CONFIGS
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--strict-splits", type=Path, default=DEFAULT_STRICT)
    parser.add_argument("--steering-splits", type=Path, default=ge.DEFAULT_SPLITS)
    parser.add_argument("--dataset", type=Path, default=ms.DEFAULT_DATASET)
    parser.add_argument("--global-output", type=Path, default=ms.DEFAULT_OUTPUT)
    parser.add_argument("--class-root", type=Path, default=CLASS_ROOT)
    parser.add_argument("--baseline", type=Path, default=ge.DEFAULT_BASELINE)
    parser.add_argument("--reuse-prepared", action="store_true", help="Reuse validated fold classifiers from --prepare-only.")
    parser.add_argument("--model", type=Path, default=ge.DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Fit fold classifiers and directions without loading the ASR model.")
    return parser.parse_args()


def pred_path(root: Path, accent: str, fold: int, config: str) -> Path:
    return root / "predictions" / accent / steering_fold(fold) / f"{config}.jsonl"


def artifact_path(root: Path, accent: str, fold: int) -> Path:
    return root / "fold_artifacts" / accent / steering_fold(fold) / "classifier_and_directions.npz"


def prepare_fold_artifacts(output, strict, steering, dataset, global_output, class_root):
    requested = {pair_id for accent in ACCENTS for fold in FOLDS for pair_id in steering[accent][steering_fold(fold)]["mean_shift_pair_ids"]}
    pairs = ms.build_pair_map(dataset, requested)
    activation_manifest = read_json(global_output / "activation_cache/manifest.json")
    act_index = {path: index for index, path in enumerate(activation_manifest["paths"])}
    activations = np.lib.format.open_memmap(global_output / "activation_cache/activations.float32.npy", mode="r")
    class_manifest = read_json(class_root / "class_activation_cache_l18/manifest.json")
    if class_manifest["paths"] != activation_manifest["paths"] or class_manifest["classes"] != list(CLASSES):
        raise ValueError("class activation cache does not match the global activation cache")
    class_means = np.lib.format.open_memmap(class_root / "class_activation_cache_l18/class_means.float32.npy", mode="r")
    frame_counts = np.load(class_root / "class_activation_cache_l18/frame_counts.int32.npy")
    evidence = {}
    for accent in ACCENTS:
        for fold in FOLDS:
            fold_name = steering_fold(fold); part = strict["accents"][strict_key(accent, fold)]
            dev, test = part["validation"], part["test"]
            dev_sentences = {item["sentence_id"] for item in dev}; dev_paths = {str(Path(item["audio"]).resolve()) for item in dev}
            test_sentences = {item["sentence_id"] for item in test}; test_speakers = {item["speaker_id"] for item in test}; dev_speakers = {item["speaker_id"] for item in dev}
            retained, removed = [], []
            for pair_id in steering[accent][fold_name]["mean_shift_pair_ids"]:
                pair = pairs[pair_id]; accent_path = str(Path(pair["accent"]["audio_path"]).resolve())
                (removed if Path(accent_path).stem in dev_sentences or accent_path in dev_paths else retained).append(pair_id)
            vector_sentences = {Path(pairs[x]["accent"]["audio_path"]).stem for x in retained}; vector_speakers = {pairs[x]["accent"]["speaker_id"] for x in retained}
            checks = {"test_vs_dev_speaker_overlap": sorted(test_speakers & dev_speakers), "test_vs_dev_sentence_overlap": sorted(test_sentences & dev_sentences), "test_vs_vector_speaker_overlap": sorted(test_speakers & vector_speakers), "test_vs_vector_sentence_overlap": sorted(test_sentences & vector_sentences), "dev_vs_vector_sentence_overlap": sorted(dev_sentences & vector_sentences)}
            if any(checks.values()) or len(retained) < 500:
                raise ValueError(f"invalid split {accent}/{fold_name}: {checks}")
            aidx = np.asarray([act_index[pairs[x]["accent"]["audio_path"]] for x in retained]); sidx = np.asarray([act_index[pairs[x]["standard"]["audio_path"]] for x in retained])
            global_direction = (np.mean(activations[sidx, LAYER], axis=0, dtype=np.float64) - np.mean(activations[aidx, LAYER], axis=0, dtype=np.float64)).astype(np.float32)
            global_direction /= max(float(np.linalg.norm(global_direction)), 1e-8)
            directions, xs, ys, group_support = [], [], [], {}
            for group, name in enumerate(CLASSES):
                paired_valid = (frame_counts[aidx, group] > 0) & (frame_counts[sidx, group] > 0)
                accent_valid = frame_counts[aidx, group] > 0
                if not paired_valid.any() or accent_valid.sum() < 50:
                    raise ValueError(f"insufficient class support {accent}/{fold_name}/{name}")
                direction = (np.mean(class_means[sidx[paired_valid], group], axis=0, dtype=np.float64) - np.mean(class_means[aidx[paired_valid], group], axis=0, dtype=np.float64)).astype(np.float32)
                directions.append(direction / max(float(np.linalg.norm(direction)), 1e-8))
                values = np.asarray(class_means[aidx[accent_valid], group], dtype=np.float32)
                xs.append(values); ys.append(np.full(len(values), group, dtype=np.int64))
                group_support[name] = {"paired_utterances": int(paired_valid.sum()), "classifier_examples": int(accent_valid.sum()), "accent_frames": int(frame_counts[aidx[accent_valid], group].sum())}
            x, y = np.concatenate(xs), np.concatenate(ys)
            mean = x.mean(0); std = x.std(0); std[std < 1e-5] = 1.0
            classifier = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=1234, solver="lbfgs")
            classifier.fit((x - mean) / std, y)
            atomic_npy(output / "fold_artifacts" / accent / fold_name / "global_direction.npy", global_direction)
            artifact = artifact_path(output, accent, fold); artifact.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(artifact, mean=mean.astype(np.float32), std=std.astype(np.float32), coefficient=classifier.coef_.astype(np.float32), intercept=classifier.intercept_.astype(np.float32), class_directions=np.stack(directions).astype(np.float32))
            evidence[f"{accent}/{fold_name}"] = {"held_out_test_speakers": sorted(test_speakers), "development_speakers": sorted(dev_speakers), "development_utterances": len(dev), "development_sentences": len(dev_sentences), "test_utterances": len(test), "original_vector_pairs": len(steering[accent][fold_name]["mean_shift_pair_ids"]), "removed_validation_sentence_pairs": len(removed), "retained_vector_pairs": len(retained), "classifier": {"type": "multinomial_logistic_regression", "C": 0.05, "class_weight": "balanced", "training_examples": int(len(y)), "training_accuracy": float(classifier.score((x-mean)/std, y)), "groups": group_support}, "checks": checks}
    atomic_json(output / "split_evidence.json", evidence)
    return evidence


def load_fold_artifacts(output, accent, fold, device):
    value = np.load(artifact_path(output, accent, fold))
    return {key: torch.from_numpy(value[key]).float().to(device) for key in ("mean", "std", "coefficient", "intercept", "class_directions")}, torch.from_numpy(np.load(output / "fold_artifacts" / accent / steering_fold(fold) / "global_direction.npy")).float().to(device)


def valid_frame_mask(audios, model, processor, device):
    features = processor.feature_extractor(audios, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
    lengths, _ = model.audio_tower._get_feat_extract_output_lengths(features.attention_mask.sum(-1).to(model.audio_tower.device))
    max_length = int(lengths.max().item())
    return torch.arange(max_length, device=device).unsqueeze(0) < lengths.to(device).unsqueeze(1)


def generate_batch(rows, model, processor, config, artifacts, global_direction, args):
    audios = [ge.load_audio(row["audio_path"], 16000) for row in rows]
    inputs = processor(text=[ge.DEFAULT_PROMPT]*len(rows), audio=audios, sampling_rate=16000, return_tensors="pt", padding=True).to(model.device)
    input_length = inputs.input_ids.shape[1]; module = model.audio_tower.layers[LAYER]
    mask = valid_frame_mask(audios, model, processor, module.self_attn.q_proj.weight.device)
    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] > mask.shape[1]:
            active_mask = torch.zeros((mask.shape[0], hidden.shape[1]), device=hidden.device, dtype=torch.bool)
            active_mask[:, :mask.shape[1]] = mask.to(hidden.device)
        else:
            active_mask = mask[:, :hidden.shape[1]].to(hidden.device)
        active = active_mask.to(dtype=torch.float32).unsqueeze(-1)
        original = hidden.float(); normed = (original - artifacts["mean"]) / artifacts["std"]
        logits = torch.einsum("btd,cd->btc", normed, artifacts["coefficient"]) + artifacts["intercept"]
        probs = torch.softmax(logits / config["temperature"], dim=-1)
        class_delta = torch.einsum("btc,cd->btd", probs, artifacts["class_directions"])
        confidence = ((probs.max(-1).values - 1.0/len(CLASSES)) / (1.0 - 1.0/len(CLASSES))).clamp(0, 1).unsqueeze(-1)
        residual = config["lambda"] * confidence * (class_delta - global_direction)
        patched = (original + config["alpha"] * global_direction +
                   config["alpha"] * active * residual).to(hidden.dtype)
        return (patched,) + output[1:] if isinstance(output, tuple) else patched
    handle = module.register_forward_hook(hook); started = time.perf_counter()
    try:
        with torch.inference_mode(): generated = model.generate(**inputs, max_new_tokens=50, do_sample=False, num_beams=1)
        torch.cuda.synchronize()
    finally:
        handle.remove()
    elapsed = time.perf_counter()-started; hypotheses = processor.batch_decode(generated[:, input_length:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    result=[]
    for row, hypothesis in zip(rows,hypotheses):
        hypothesis=hypothesis.strip(); metric=ge.utterance_metrics(row["reference"],hypothesis); tokens=len(processor.tokenizer(hypothesis,add_special_tokens=False).input_ids)
        result.append({**{k:row[k] for k in ("key","accent","fold","speaker_id","sentence_id","audio_path","reference","baseline_hypothesis","baseline_wer")},"steered_hypothesis":hypothesis,"steered_wer":metric["wer"],"delta_wer":metric["wer"]-row["baseline_wer"],"steered_word_hits":metric["word_hits"],"steered_word_substitutions":metric["word_substitutions"],"steered_word_deletions":metric["word_deletions"],"steered_word_insertions":metric["word_insertions"],"reference_words":metric["reference_words"],"steered_exact_match":metric["exact_match"],"generated_tokens":tokens,"hit_generation_cap":tokens>=49,"batch_size":len(rows),"batch_generation_seconds":round(elapsed,6),"generated_utc":datetime.now(timezone.utc).isoformat(),"configuration":config,"oracle_phone_alignment":False,"padding_steered":False})
    return result


def run_config(rows, model, processor, output, config, accent, fold, root, batch_size):
    path=pred_path(root,accent,fold,config["name"]); existing=ge.read_jsonl(path); by_key={x["key"]:x for x in existing}
    if len(by_key)!=len(existing): raise ValueError(f"duplicate rows in {path}")
    pending=[x for x in rows if x["key"] not in by_key]
    if not pending: return
    device=model.audio_tower.layers[LAYER].self_attn.q_proj.weight.device; artifacts,global_direction=load_fold_artifacts(output,accent,fold,device); path.parent.mkdir(parents=True,exist_ok=True)
    run_args=SimpleNamespace(batch_size=batch_size)
    with path.open("a",encoding="utf-8") as handle:
        for start in tqdm(range(0,len(pending),batch_size),desc=f"{accent} f{fold} {config['name']}",leave=False):
            for item in generate_batch(pending[start:start+batch_size],model,processor,config,artifacts,global_direction,run_args): handle.write(json.dumps(item,ensure_ascii=False)+"\n"); handle.flush()


def select_and_evaluate(output, strict, baseline, model, processor, batch_size):
    selection={}
    for accent in ACCENTS:
        for fold in FOLDS:
            rows=[row_from_split(item,accent,fold) for item in strict["accents"][strict_key(accent,fold)]["validation"]]
            for config in CONFIG_BY_NAME.values(): run_config(rows,model,processor,output,config,accent,fold,output/"development",batch_size)
            expected={x["key"] for x in rows}; scores=[]
            for config in CONFIG_BY_NAME.values():
                generated=ge.read_jsonl(pred_path(output/"development",accent,fold,config["name"]))
                if {x["key"] for x in generated}!=expected: raise RuntimeError("incomplete development condition")
                scores.append({"configuration":config["name"],**candidate_counts(generated)})
            best=min(scores,key=lambda x:(x["corpus_wer"],CONFIG_BY_NAME[x["configuration"]]["lambda"],CONFIG_BY_NAME[x["configuration"]]["temperature"],x["configuration"]))
            selection[f"{accent}/{steering_fold(fold)}"]={"selected_configuration":best["configuration"],"selection_metric":"development_corpus_wer","tie_break":"WER, lower_lambda, lower_temperature, name","development_scores":scores}
    atomic_json(output/"confidence_residual_selection.json",selection)
    for accent in ACCENTS:
        for fold in FOLDS:
            test_rows=baseline_test_rows(baseline,accent,fold)
            selected=CONFIG_BY_NAME[selection[f"{accent}/{steering_fold(fold)}"]["selected_configuration"]]
            run_config(test_rows,model,processor,output,selected,accent,fold,output/"heldout_test",batch_size)
            # Run the strict global fallback on every fold. This uses the same
            # development-excluded vector as the residual and isolates the
            # value of conditioning from vector-construction effects.
            run_config(test_rows,model,processor,output,CONFIG_BY_NAME["global_l18_a5"],accent,fold,output/"heldout_test_strict_global",batch_size)
    return selection


def summarize(output,baseline,selection,global_output):
    baseline_by_key={x["key"]:x for x in baseline}; refs_all=[]; hypotheses={"baseline":{},"global_l18_a5":{},"strict_global_l18":{},"confidence_residual":{}}; folds=[]
    for accent in ACCENTS:
        for fold in FOLDS:
            refs=baseline_test_rows(baseline,accent,fold); config=selection[f"{accent}/{steering_fold(fold)}"]["selected_configuration"]
            candidate={x["key"]:x["steered_hypothesis"] for x in ge.read_jsonl(pred_path(output/"heldout_test",accent,fold,config))}; global_h={x["key"]:x["steered_hypothesis"] for x in ge.read_jsonl(global_output/"full_test_l18_a5/predictions"/accent/steering_fold(fold)/"layer_18_alpha_5.jsonl")}; strict_global={x["key"]:x["steered_hypothesis"] for x in ge.read_jsonl(pred_path(output/"heldout_test_strict_global",accent,fold,"global_l18_a5"))}; base_h={x["key"]:baseline_by_key[x["key"]]["hypothesis"] for x in refs}
            if set(candidate)!={x["key"] for x in refs}: raise RuntimeError(f"incomplete test output {accent}/{fold}")
            per={"baseline":full_metrics(refs,base_h),"global_l18_a5":full_metrics(refs,global_h),"strict_global_l18":full_metrics(refs,strict_global),"confidence_residual":full_metrics(refs,candidate)}
            folds.append({"accent":accent,"fold":steering_fold(fold),"test_speaker":refs[0]["speaker_id"],"selected_configuration":config,**{f"{s}_{k}":v for s,values in per.items() for k,v in values.items()}})
            refs_all.extend(refs); hypotheses["baseline"].update(base_h); hypotheses["global_l18_a5"].update(global_h); hypotheses["strict_global_l18"].update(strict_global); hypotheses["confidence_residual"].update(candidate)
    overall={s:full_metrics(refs_all,h) for s,h in hypotheses.items()}; accents=[]
    for accent in ACCENTS:
        refs=[x for x in refs_all if x["accent"]==accent]; accents.append({"accent":accent,**{f"{s}_{k}":v for s,h in hypotheses.items() for k,v in full_metrics(refs,h).items()}})
    for path,rows in ((output/"confidence_residual_results.csv",folds),(output/"per_accent_results.csv",accents)):
        with path.open("w",newline="",encoding="utf-8") as handle: writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic_json(output/"summary.json",{"overall":overall,"per_accent":accents,"per_fold":folds})


def main():
    args=parse_args();args.output.mkdir(parents=True,exist_ok=True);started=time.perf_counter();started_utc=datetime.now(timezone.utc).isoformat()
    strict,steering,dataset=read_json(args.strict_splits),read_json(args.steering_splits),read_json(args.dataset);baseline=ge.read_jsonl(args.baseline)
    if args.reuse_prepared:
        prepared=read_json(args.output/"preparation_manifest.json");evidence=prepared["folds"]
        if sum(artifact_path(args.output,a,f).exists() for a in ACCENTS for f in FOLDS)!=12: raise RuntimeError("prepared artifacts are incomplete")
    else:
        evidence=prepare_fold_artifacts(args.output,strict,steering,dataset,args.global_output,args.class_root)
    if args.prepare_only:
        atomic_json(args.output/"preparation_manifest.json",{"finished_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":time.perf_counter()-started,"method":"confidence-gated phonetic residual steering","classifier":"fold-specific balanced multinomial logistic regression","folds":evidence})
        print("classifier preparation complete")
        return
    model_args=SimpleNamespace(model=args.model,max_memory_per_gpu="9GiB",cpu_memory="64GiB");model,processor=ge.load_model(model_args)
    if args.smoke:
        rows=[row_from_split(x,"arabic",1) for x in strict["accents"][strict_key("arabic",1)]["validation"][:2]];run_config(rows,model,processor,args.output,CONFIG_BY_NAME["residual_l050_t10"],"arabic",1,args.output/"smoke",args.batch_size);print("smoke complete");return
    selection=select_and_evaluate(args.output,strict,baseline,model,processor,args.batch_size);summarize(args.output,baseline,selection,args.global_output)
    manifest={"started_utc":started_utc,"finished_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":time.perf_counter()-started,"method":"confidence-gated phonetic residual steering","equation":"d_t=d_global+lambda*g_t*(sum_c p(c|H_t)d_c-d_global)","layer":LAYER,"classes":list(CLASSES),"candidate_configurations":list(CONFIG_BY_NAME.values()),"classifier":"fold-specific balanced multinomial logistic regression on permitted class-pooled L18 training activations","test_transcripts_used_for_selection":False,"test_phone_labels_used_at_inference":False,"padding_steered":False,"folds":evidence}
    atomic_json(args.output/"run_manifest.json",manifest)
    for name,values in read_json(args.output/"summary.json")["overall"].items():print(f"{name}: WER={100*values['corpus_wer']:.3f}% CER={100*values['cer']:.3f}% exact={values['exact_matches']}")


if __name__=="__main__":main()
