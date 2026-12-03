# CARTS-LoRA: Canonical-Activation Residual Transport with Safe Routing

## Purpose

CARTS-LoRA tests whether a single global accent-to-canonical direction can be replaced by several input-conditioned canonicalization modes. It is deployed on top of the strict rank-16 LoRA system, with an identity fallback intended to prevent harm on uncertain or out-of-distribution inputs.

## Method

For every accent, held-out-speaker fold, and zero-based audio-encoder layer 16--19, CARTS is fitted only from admissible standard/accented activation pairs. Target speakers, target-test sentences, and strict-development sentences are excluded. Standard-speaker offsets are removed before fitting.

The fitted transport contains:

- a rank-32 PCA representation of the accented hidden state;
- a rank-16 PCA representation of the canonical residual;
- four unsupervised residual modes from K-means;
- a multinomial logistic router from the pooled accented state to those modes;
- entropy and out-of-distribution gates, with identity as the fallback;
- energy-normalized intervention strength across multiple layers.

The router uses no accent label, phone label, transcript, test WER, or forced alignment at inference. Two transport forms were evaluated on development data: the full predicted correction and a conditional residual beyond the fold-global direction.

Mean fitting diagnostics across folds show that the four-mode transport is geometrically meaningful but not speaker-invariant enough by itself: training router accuracy is approximately 0.91--0.93, leave-one-training-speaker-out accuracy is approximately 0.31--0.37 (chance 0.25), and mixture-to-target cosine is approximately 0.80 versus 0.70--0.71 for the global residual. This gap motivated the explicit identity/OOD gate.

## Frozen development selection

Selection used accent-pooled strict-development corpus WER, never held-out test WER.

| Accent | LoRA development WER | Frozen deployment | Selected development WER |
|---|---:|---|---:|
| Arabic | 7.875% | residual CARTS, layers 16--19, strength 1 | 7.745% |
| Hindi | **5.623%** | **identity / LoRA only** | **5.623%** |
| Spanish | 10.535% | direct CARTS, layers 16--19, strength 1 | 10.308% |

The selection file was copied and SHA-256 hashed before held-out evaluation. Its digest is `d051ab16300a9a1e0b02c5bfd84955135a777634b0ef09e3a53f2465373598f9`.

## Held-out result

| System | WER | CER (no spaces) | Text-derived PER | Exact matches |
|---|---:|---:|---:|---:|
| Rank-16 LoRA | **8.309%** | **4.625%** | 8.849% | **2,227** |
| CARTS-LoRA | 8.324% | 4.635% | **8.845%** | 2,222 |

CARTS changes overall WER by **+0.015 percentage points** relative to LoRA, with paired 95% bootstrap CI **[-0.067, +0.088]**. This is a statistical tie, not an improvement. PER changes by -0.004 points, 95% CI [-0.078, +0.058].

Per-accent WER changes versus LoRA are Arabic -0.027 points, Hindi -0.018, and Spanish +0.091; all corresponding intervals cross zero. At utterance level, 21 improve, 3,710 tie, and 31 degrade. At speaker level, 4 improve, 1 ties, and 7 degrade. Six utterances improve by at least two word errors while nine regress by at least two.

The small Hindi discrepancy despite selecting `lora_only` comes from regenerating deterministic-greedy outputs in a separate model-loading run; the original saved LoRA hypotheses remain the primary LoRA baseline.

## Interpretation

The learned residual geometry is stronger than a global direction on the fitting pairs and improves pooled development WER for Arabic and Spanish, but that gain does not transfer reliably to unseen held-out speakers. The safe router limits the magnitude of the failure—only 52 of 3,762 hypotheses change relative to the saved LoRA predictions—but it does not establish a positive ASR result. CARTS is therefore retained as a novel, carefully controlled negative experiment rather than promoted as the final model.

Complete gate-bin, OOD, utterance, accent, speaker, phone, and articulatory diagnostics are under `analysis/carts_robustness/` and `analysis/`.
