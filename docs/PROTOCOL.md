# Final Evaluation Protocol

## Data and split discipline

- Dataset: L2-ARCTIC Arabic-, Hindi-, and Spanish-accented English.
- Final test population: 3,762 utterances, 12 held-out speakers, 33,120 reference words.
- Each accent has four strict folds. The target speaker is used only for the fold's final test evaluation.
- Steering-vector formation excludes the target speaker, every target-test sentence, and every strict-development sentence.
- Configuration selection uses only the strict development partition. Test transcripts and test phone labels are never used by the inference methods or selectors.
- Split evidence and explicit empty-overlap checks are saved with each method.

## Systems

1. Unmodified Qwen2-Audio-7B baseline.
2. Original global activation steering at zero-based encoder layer 18 (the 19th encoder block), alpha 5.
3. Existing 12-fold rank-16 LoRA system.
4. Fold-wise energy-normalized multi-layer steering.
5. One globally pooled multi-layer configuration selected from all strict development folds.
6. Accent-pooled energy-normalized multi-layer steering: one configuration per accent, selected after pooling that accent's four development folds.
7. Confidence-gated phonetic residual steering, with phonetic classes predicted from unmodified layer-18 states and no oracle alignment at inference.

## Multi-layer intervention

For a layer set `L`, each fold-specific direction is unit normalized. A declared total strength `s` is distributed as

`coefficient = s / sqrt(|L|)`.

Thus the sum of squared per-layer coefficients equals `s^2`; larger layer sets do not receive a larger intervention merely because they contain more hooks. Candidate layer sets and strengths are declared before held-out evaluation.

The strongest development-selected accent-pooled configuration is:

- Arabic: zero-based layers 16, 17, 18, 19; total strength 2.5.
- Hindi: zero-based layers 16, 17, 18, 19; total strength 2.5.
- Spanish: zero-based layer 16; alpha 5.

## Deployable phonetic residual

Seven broad classes are used: stop, fricative, affricate, nasal, approximant/liquid, vowel, and silence/other. Fold-specific balanced multinomial logistic classifiers are trained on permitted class-pooled layer-18 activations. Strict development audio excluded from fitting gives 99.22% accuracy, 98.80% balanced accuracy, and 98.95% macro F1 over 6,550 class summaries.

At inference, class probabilities come from the unmodified current encoder states. The residual is

`r_t = lambda * g_t * (sum_c p(c | H_t) d_c - d_global)`.

The applied intervention is `alpha * d_global + alpha * valid_t * r_t`. Therefore lambda zero exactly recovers global steering, and only the class-specific residual is suppressed on padded frames. No test transcript, TextGrid, reference phone, or forced alignment is used at inference.

## Metrics

- Primary: corpus WER.
- Additional: macro utterance WER, no-space CER, exact matches, and text-derived PER.
- Linguistic: phone confusions and error rates; consonant place/manner/voicing; vowel height/backness/rounding; human pronunciation-event subsets.
- Uncertainty: paired utterance bootstrap with 5,000 replicates and fixed seed 1234.
- PER is canonical TextGrid phones versus the first CMUdict pronunciation of each ASR-hypothesis word. It is not direct acoustic phone recognition.

## Compute

Qwen2-Audio-7B is sharded over all three RTX 2080 Ti 11 GB GPUs in Slurm job 102746. The audio tower and early language layers are on GPU 0, middle decoder layers on GPU 1, and late decoder layers plus output head on GPU 2. Autoregressive dependencies prevent perfectly equal instantaneous utilization, but all three devices hold active model shards and participate in every inference batch.
