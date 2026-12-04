# Phonetic Analysis and Linguistically-Aware Activation Steering for Accent-Robust ASR

Course project by **Hanvitha Saraswathi Mukkamala (2025701053)**. This repository reproduces activation steering for Qwen2-Audio-7B, analyzes its phonetic behavior on L2-ARCTIC, and introduces **Layer-Sensitivity-Allocated LoRA (LSA-LoRA)**.

## Main result

All final systems use the same strict union of 3,762 utterances from 12 held-out speakers and 33,120 reference words.

| System | WER | CER | Text-derived PER | Exact transcripts |
|---|---:|---:|---:|---:|
| Qwen2-Audio-7B | 14.846% | 4.706% | 14.281% | 1,976 |
| Global steering | 12.986% | 6.203% | 11.941% | 1,877 |
| AP-EMAS steering | 12.107% | 4.939% | 11.584% | 2,034 |
| Uniform rank-16 LoRA | 8.309% | 4.625% | 8.849% | 2,227 |
| **LSA-LoRA** | **7.823%** | **4.353%** | **8.508%** | **2,293** |

LSA-LoRA reduces WER by **0.486 percentage points / 5.85% relative** versus uniform LoRA. The paired 95% bootstrap interval is **[-0.684, -0.305]**. It uses approximately 1.6% fewer trainable adapter parameters than uniform rank-16 LoRA.

## Method

The 32-layer development scan showed that accent-relevant steering is concentrated around the middle audio-encoder blocks. LSA-LoRA converts this development-only observation into a parameter-allocation prior:

| Audio-encoder blocks (one-based) | LoRA rank per q/v projection |
|---|---:|
| 1-8 | 8 |
| 9-15 | 12 |
| **16-21** | **40** |
| 22-28 | 12 |
| 29-32 | 8 |

The total rank sum is 504 versus 512 for uniform rank-16 LoRA. LoRA is applied only to the audio encoder's query and value projections.

## Repository structure

```text
dataset/       L2-ARCTIC and VCTK dataset builders
steering/      split generation, mean shifts, and steering evaluation
finetune/      LoRA training, inference, configs, and strict splits
evaluation/    AP-EMAS, CARTS, LSA-LoRA selection, metrics, and analysis
locate/        original layer-sensitivity analysis implementation
tools/         dataset validation and download helpers
scripts/       public-release and submission utilities
results/       compact final tables, figures, and frozen selections
docs/          method, protocol, failure analysis, and reproduction notes
```

Large model weights and copyrighted/raw audio are intentionally excluded from GitHub.

## Installation

Python 3.11 and CUDA 12.x were used for the final experiments.

```bash
git clone https://github.com/Hanvitha-23/Accent-Robust-ASR
cd Accent-Robust-ASR-Final-GitHub
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Qwen2-Audio-7B is downloaded from `Qwen/Qwen2-Audio-7B`. Three 11 GB GPUs are sufficient when the model is sharded using the supplied `device_map: auto` configuration.

## Data

1. Download L2-ARCTIC and CMU-ARCTIC from their official sources.
2. Arrange them under `data/l2arctic/` and `data/cmu_arctic/` as described in `docs/UPSTREAM_README.md`.
3. Build and validate paired data:

```bash
python dataset/l2arctic_dataset.py
python finetune/prepare_steering_aligned_data.py \
  --dataset data/l2arctic_locate_dataset.json \
  --splits experiment_outcome/steering_l2arctic/splits.json \
  --output finetune/data/l2arctic_strict_aligned_splits.json \
  --accents arabic,hindi,spanish
python tools/validate_datasets.py
```

The checked-in strict split file records the exact evaluation population but contains paths from the original cluster. Remap it to a local dataset root with:

```bash
python scripts/remap_split_paths.py \
  --input finetune/data/l2arctic_strict_aligned_splits.json \
  --dataset-root /path/to/l2arctic \
  --output finetune/data/l2arctic_strict_aligned_splits.local.json \
  --verify
```

The exact test-set manifest/export instructions and public link are in [TEST_SET.md](TEST_SET.md).

## Download checkpoints

The 12 fold-specific LSA-LoRA adapters are hosted separately:

**Hugging Face:** https://huggingface.co/Hanvitha-51/lsa-lora-qwen2-audio

```bash
python scripts/download_checkpoints.py \
  --repo-id Hanvitha-51/lsa-lora-qwen2-audio \
  --output checkpoints/lsa_lora
```

The 13 GB Qwen2-Audio base model is not duplicated in the adapter repository.

## Train LSA-LoRA

Run one strict fold:

```bash
python finetune/train.py \
  --config finetune/config/l2arctic_layer_sensitivity_lora_public.yaml \
  --accent arabic/leave_both_fold1 \
  --output_dir outputs/arabic_fold1
```

Run all 12 folds (from the repository root, after creating the `.local.json` split with `remap_split_paths.py`):

```bash
for accent in arabic hindi spanish; do
  for fold in 1 2 3 4; do
    python finetune/train.py \
      --config finetune/config/l2arctic_layer_sensitivity_lora_public.yaml \
      --accent ${accent}/leave_both_fold${fold} \
      --output_dir outputs/lsa_lora/${accent}_fold${fold}
  done
done
```

Run commands from the repository root: the config paths are repository-relative, and if `splits_json` is not found the loader falls back to generating a different split. `finetune/scripts/run_l2arctic_lsa_lora_2080ti.sh` is the exact launcher used on the original 3x RTX 2080 Ti cluster (local model cache and `.conda-qwen` environment).

## Inference

```bash
python finetune/evaluate.py \
  --config finetune/config/l2arctic_layer_sensitivity_lora_public.yaml \
  --accent arabic/leave_both_fold1 \
  --adapter_path checkpoints/lsa_lora/adapters/arabic_fold1 \
  --output_dir outputs/evaluation
```

## Development selection and final evaluation

The deployment rule was frozen before held-out generation: choose LSA-LoRA for an accent only if pooled development word errors decrease and it is non-worse in at least three of four folds; otherwise fall back to uniform LoRA.

```bash
PYTHONPATH=evaluation python evaluation/select_lsa_lora.py
PYTHONPATH=evaluation python evaluation/analyze_final_project.py --bootstrap 5000
PYTHONPATH=evaluation python evaluation/summarize_final_speakers.py
PYTHONPATH=evaluation python evaluation/summarize_final_linguistic_deltas.py
PYTHONPATH=evaluation python evaluation/plot_final_project.py
```

The frozen selection and its SHA-256 are under `results/selections/`.

## Important negative results

- Adaptive alpha improved CER and speaker coverage but not aggregate WER.
- Oracle class-aware steering failed: 19.348% versus 12.374% WER on the identical 600-utterance pilot.
- Confidence-gated phonetic residual steering significantly degraded WER.
- Fold-wise best-layer selection overfit the small development folds.
- CARTS-LoRA tied rather than beat LoRA: 8.324% versus 8.309% WER.

These failures are retained in [the detailed experiment journey](docs/DETAILED_EXPERIMENT_JOURNEY.md).

## Reproducibility and claim boundaries

- Hyperparameters are selected only from strict development partitions.
- Frozen selection files are hashed before test generation.
- Confidence intervals use 5,000 paired utterance-bootstrap replicates.
- PER is text-derived from canonical TextGrid phones and CMUdict hypotheses; it is not direct acoustic phone recognition.
- LSA-LoRA also changed the training schedule relative to the earlier uniform LoRA run. A schedule-matched uniform control is future work if the gain must be attributed solely to rank allocation.

## Submission links

- Public GitHub: https://github.com/Hanvitha-23/Accent-Robust-ASR
- Hugging Face checkpoints: https://huggingface.co/Hanvitha-51/lsa-lora-qwen2-audio
- Public test-set Google Drive: https://drive.google.com/drive/folders/1sCSaXTXN9Q_Iv2rWBhWkFzzXkqbiiunA?usp=sharing

Run `python scripts/update_submission_links.py ...` after creating these repositories. Then run `python scripts/verify_submission.py` before submission.

## Attribution

This work extends the official repository for *Activation Steering for Accent Adaptation in Large Audio Language Models* by Sun et al. The original repository is <https://github.com/GinoShun/Accent-Activation-Steering>. See `LICENSE` and `docs/UPSTREAM_README.md`.

