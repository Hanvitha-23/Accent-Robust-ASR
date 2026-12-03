# Reproduction Guide

## Repository and environment

Run from the repository root. The completed environment is `.conda-qwen`; the local Qwen2-Audio-7B checkpoint and L2-ARCTIC data are referenced by the scripts' defaults. One model replica is sharded across three 11 GB GPUs.

For a Slurm allocation exposing three GPUs:

```bash
cd Accent-Robust-ASR-Final-GitHub
export PYTHONPATH=evaluation
export CUDA_VISIBLE_DEVICES=0,1,2
```

The evaluators append JSONL predictions and skip existing utterance keys, so interrupted jobs resume from their checkpoints.

## AP-EMAS experiment

Fold-wise candidate selection and held-out evaluation:

```bash
.conda-qwen/bin/python evaluation/evaluate_l2arctic_multilayer_strict.py \
  --output experiment_outcome/final_project/multilayer_global \
  --batch-size 12
```

Globally pooled selector and accent-pooled final selector:

```bash
.conda-qwen/bin/python evaluation/evaluate_l2arctic_pooled_multilayer.py \
  --output experiment_outcome/final_project/multilayer_global \
  --batch-size 12

.conda-qwen/bin/python evaluation/evaluate_l2arctic_accent_pooled_multilayer.py \
  --output experiment_outcome/final_project/multilayer_global \
  --batch-size 12
```

## Exhaustive layer diagnostic

```bash
.conda-qwen/bin/python evaluation/evaluate_l2arctic_multilayer_strict.py \
  --output experiment_outcome/final_project/all_layer_global \
  --all-layer-scan --batch-size 16
```

This evaluates zero-based layers 0--31 independently at alpha 5 on every strict development fold. The test result produced after development selection is exploratory; the bar plot and layer-choice answer use pooled development WER.

## Confidence-gated residual control

Prepare fold-specific classifiers and vectors:

```bash
.conda-qwen/bin/python evaluation/evaluate_l2arctic_confidence_residual.py \
  --output experiment_outcome/final_project/confidence_residual \
  --prepare-only

.conda-qwen/bin/python evaluation/evaluate_residual_classifier.py \
  --output experiment_outcome/final_project/confidence_residual
```

Run development selection, selected test inference, and matched strict-global controls:

```bash
.conda-qwen/bin/python evaluation/evaluate_l2arctic_confidence_residual.py \
  --output experiment_outcome/final_project/confidence_residual \
  --reuse-prepared --batch-size 12
```

## Final analysis and figures

```bash
PYTHONPATH=evaluation .conda-qwen/bin/python \
  evaluation/analyze_final_project.py --bootstrap 5000

.conda-qwen/bin/python evaluation/summarize_final_linguistic_deltas.py
.conda-qwen/bin/python evaluation/summarize_final_speakers.py

MPLBACKEND=Agg .conda-qwen/bin/python evaluation/plot_final_project.py
MPLBACKEND=Agg .conda-qwen/bin/python evaluation/plot_final_phone_regressions.py
MPLBACKEND=Agg .conda-qwen/bin/python evaluation/plot_residual_classifier.py
```

Bootstrap seed is 1234. Negative deltas in paired tables favor the candidate. PER is TextGrid-canonical versus CMUdict-hypothesis phone alignment, not direct acoustic phone decoding.
