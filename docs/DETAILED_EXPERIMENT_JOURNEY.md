# Detailed Experiment Journey, Change Log, Decisions, and Failure Analysis

**Project:** Phonetic Analysis and Linguistically-Aware Activation Steering for Accent-Robust ASR  
**Student:** Hanvitha Saraswathi Mukkamala (2025701053)  
**Base model:** Qwen2-Audio-7B  
**Primary data:** L2-ARCTIC Arabic-, Hindi-, and Spanish-accented English  
**Strict final evaluation:** 3,762 utterances, 12 held-out speakers, 33,120 reference words  
**Final improved trained method:** Layer-Sensitivity-Allocated LoRA (LSA-LoRA)  
**Final training-free steering method:** Accent-Pooled Energy-Normalized Multi-Layer Activation Steering (AP-EMAS)

## 1. Direct answer: what was done after the mid-semester evaluation?

The work proceeded in two connected stages.

1. The proposal and mid-semester plan were addressed first: reproduce global steering, perform phonetic and speaker analysis, test adaptive strength, test class-aware steering, and investigate multi-layer steering.
2. The results of those experiments were then used to design additional methods: exhaustive 32-layer diagnosis, AP-EMAS, a deployable confidence-gated phonetic residual, CARTS-LoRA, and finally LSA-LoRA.

The exact mid-semester plan was **not** completed as a blind checklist. The oracle class-aware upper-bound experiment failed badly. Under the predeclared stopping rule, the proposed first-pass-ASR/forced-alignment two-pass system and the exact combined multi-layer-plus-class-aware system were therefore not run in their original form. Continuing that branch after an oracle failure would have consumed compute without a sound experimental justification. A later deployable class-prediction residual was nevertheless evaluated as a stronger diagnostic and also failed.

The final experimental progression is therefore:

`global steering reproduction -> linguistic diagnosis -> adaptive/class-aware failures -> AP-EMAS steering improvement -> CARTS negative result -> layer-guided LSA-LoRA -> significant improvement over LoRA`

This distinction is important for the final presentation: AP-EMAS is the successful training-free activation-steering contribution, while LSA-LoRA is the final overall ASR system that beats the earlier LoRA baseline.

## 2. Starting point: proposal objectives

The project proposal specified five main objectives:

1. reproduce global activation steering on Arabic, Hindi, and Spanish accented English;
2. go beyond utterance WER and identify phoneme-level changes;
3. analyze place, manner, voicing, vowel height, vowel backness, and rounding;
4. compare accents and selected encoder layers;
5. improve the method using linguistically aware, adaptive, phone-aware, or class-aware steering.

The proposal also requested L2-ARCTIC as the primary corpus, CMU-ARCTIC as the standard reference corpus, and VCTK as an additional validation corpus. The final model-development and frozen comparison focused on L2-ARCTIC because it supplies the strict speaker folds, phone alignments, and pronunciation annotations needed for the main questions. CMU-ARCTIC was used to construct paired standard/accented directions. VCTK was fully downloaded, validated, and prepared, but it was not made part of the final LSA-LoRA held-out claim.

## 3. Dataset, model, and environment preparation

### 3.1 Dataset status

- **L2-ARCTIC:** all 24 speakers validated; WAV, TextGrid, PROMPTS, and manual annotations available.
- **Priority accents:** four speakers each for Arabic, Hindi, and Spanish.
- **CMU-ARCTIC:** BDL, CLB, RMS, and SLT downloaded and validated, with 1,132 WAV files per speaker.
- **VCTK 0.92:** complete 11.7 GB archive verified by MD5, extracted, and paired JSON produced.
- **L2 paired JSON:** 91,584 pairs, zero missing audio paths, and zero audio/sentence-ID mismatches.
- **VCTK paired JSON:** 25,551 pairs, zero missing audio paths, and zero audio/sentence-ID mismatches.

The complete setup evidence is in `../../SETUP_STATUS.md` (not included in the public release). A reusable validation script was added at [`../../tools/validate_datasets.py`](../tools/validate_datasets.py).

### 3.2 Model and GPU setup

The pinned Qwen2-Audio-7B checkpoint revision is `dd84470756e6277a71d4d7188773a43cde92696e`. The model was run offline from the repository cache. Because one full model cannot fit on a single 11 GB card, the model was sharded across three RTX 2080 Ti GPUs:

- GPU 0: audio tower, projector, embeddings, and early language layers;
- GPU 1: middle language-model layers;
- GPU 2: late layers, final normalization, and output head.

All three GPUs participate in each forward/backward pass. Their instantaneous utilization is not expected to be identical because the model shards execute sequential dependencies.

### 3.3 Strict data protocol

There are four speaker-held-out folds for each of three accents. For every fold:

- one target speaker is used only for held-out testing;
- development utterances are separated from vector/model fitting;
- target-test sentences are excluded from vector construction;
- configuration choice uses development data only;
- final test labels are not used by the selector.

The union contains 3,762 utterances and 33,120 reference words. The same evaluation keys are used when systems are compared.

## 4. Work completed before and at the mid-semester evaluation

### 4.1 Reproduction of the global steering baseline

The original global direction at encoder layer \(l\) is

\[
d_l=\mu_l^{\text{standard}}-\mu_l^{\text{accent}}, \qquad
\hat d_l=d_l/\|d_l\|_2.
\]

The frozen reproduction adds \(5\hat d_{18}\) to every audio-encoder time step at zero-based layer 18, which is the 19th block in one-based numbering.

| System | WER | CER | Text-derived PER | Exact matches |
|---|---:|---:|---:|---:|
| Unmodified Qwen2-Audio | 14.846% | 4.706% | 14.281% | 1,976 |
| Global L18, alpha 5 | 12.986% | 6.203% | 11.941% | 1,877 |
| Uniform rank-16 LoRA | 8.309% | 4.625% | 8.849% | 2,227 |

Global steering reduced WER by 1.860 percentage points but made CER and exact-match count worse. It improved only 7 of 12 speakers. This inconsistency motivated the later methods.

### 4.2 Why only layer 18 was initially used

The initial experiment did not arbitrarily choose one layer. A paper-style search evaluated zero-based layers 15--19 with strengths 0.5, 1, 2, and 5. Leave-one-accent-out selection chose zero-based layer 18 and alpha 5 for all target accents. The paper's “15--19” description is a useful search region; it does not mean that all five layers should receive a full alpha-5 vector simultaneously.

The mid-semester question correctly identified that a five-layer window still does not establish the best layer among all 32 blocks. That question was answered later by an exhaustive development-only scan described in Section 7.

### 4.3 Linguistic analysis completed

The following analyses were completed on the shared test data:

- word, character, and text-derived phone error rates;
- exact-match and utterance outcome counts;
- 12-speaker and three-accent breakdowns;
- phone error rates and phone confusion matrices;
- consonant place, manner, and voicing;
- vowel height, backness, and rounding;
- human pronunciation events on 552 manually annotated utterances;
- F1/F2 formant extraction with plausibility, bandwidth, energy, and duration filtering;
- data-efficiency and steering-vector cosine stability.

These analyses established concrete failure cases for global steering. For example, Hindi /F/ improved while Hindi /TH/ worsened; some Arabic annotated substitutions and deletions did not benefit; and the same accent direction helped some speakers while harming others.

## 5. Mid-semester next-step completion matrix

| Mid-semester next step | Status | What was actually done | Outcome |
|---|---|---|---|
| A. Multi-layer global steering | **Completed** | Development sweeps over declared middle-layer sets with energy normalization; fold-wise, globally pooled, and accent-pooled variants | AP-EMAS reached 12.107% WER, significantly better than global steering |
| B. Single-layer oracle class-aware steering | **Completed as controlled pilot** | Seven mutually exclusive broad classes at layer 18 using reference alignments | Failed: 19.348% versus 12.374% matched global WER |
| Adaptive steering strength | **Completed** | Alpha selected per strict fold from development data | 13.487% WER; better CER/coverage but worse WER than fixed global |
| First-pass ASR + forced-alignment two-pass steering | **Not run in the exact proposed form** | Stopped after the oracle upper bound failed | Scientifically justified stopped branch, not a missing fabricated result |
| Predicted/deployable class-aware method | **Completed later in an alternative form** | Balanced logistic class predictor and confidence-gated phonetic residual | 13.807% WER; significantly worse than matched strict global |
| C. Combined multi-layer + class-aware steering | **Not run in the exact proposed form** | Multi-layer component was completed independently; class component failed | AP-EMAS retained; failed class residual not combined into final method |
| Full 12-fold evaluation | **Completed for viable final methods** | Baseline, global, AP-EMAS, confidence residual, LoRA, CARTS, and LSA-LoRA | Complete 3,762-utterance comparisons and paired bootstrap intervals |
| Speaker/phone analysis and reproducibility | **Completed** | Per-speaker, phone, articulatory, manual-event, manifests, hashes, and split evidence | Saved under `analysis/` and method directories |

Therefore, the correct answer is: **the actionable mid-semester next steps were executed first, but failed branches were stopped under an explicit rule. The exact two-pass and exact combined class-aware systems were not claimed as completed.**

## 6. Experiments directly motivated by the mid-semester plan

### 6.1 Adaptive global alpha

#### Motivation

Global alpha 5 improved aggregate WER but was inconsistent across accents and speakers. The hypothesis was that development-selected strengths could avoid over-steering.

#### Method

For each fold, alpha was selected from \(\{0,0.5,1,2,3,4,5,7.5\}\) using strict development corpus WER. All 60 recorded speaker/sentence overlap checks were empty.

#### Result

| Method | WER | CER | PER | Exact |
|---|---:|---:|---:|---:|
| Fixed global alpha 5 | **12.986%** | 6.203% | **11.941%** | 1,877 |
| Adaptive alpha | 13.487% | **5.180%** | 12.803% | **1,946** |

Adaptive alpha improved 10 of 12 speakers relative to baseline instead of 7 of 12, reduced CER, and recovered 69 exact matches relative to fixed global steering. However, its WER was 0.501 points worse; the paired 95% interval `[-0.176, +1.177]` did not establish an improvement. This is a useful robustness/fidelity trade-off, not the final WER method.

### 6.2 Oracle articulatory-class-aware steering

#### Motivation

The proposal's primary linguistic hypothesis was that a single accent vector is too coarse. Separate directions were created for stops, fricatives, affricates, nasals, approximants/liquids, vowels, and silence/other.

#### Controlled oracle test

At layer 18, the ground-truth aligned class selected the vector at each time step. This was explicitly an oracle experiment, not a deployable method.

| Matched 600-utterance pilot | WER | CER | PER | Exact |
|---|---:|---:|---:|---:|
| Baseline | 14.307% | 4.388% | 13.661% | 300 |
| Global L18 alpha 5 | **12.374%** | **5.724%** | **11.329%** | **291** |
| Oracle class-aware | 19.348% | 10.199% | 16.557% | 222 |

Oracle class-aware steering was 6.974 WER points worse than matched global steering, with paired 95% CI `[+5.036, +8.815]`. Even perfect class identity did not rescue the method.

#### Failure diagnosis

- Broad class directions remained moderately similar: mean within-fold pairwise cosine was 0.593.
- Hard framewise vector switching created discontinuities.
- A global accent transformation contains utterance-level/contextual information that is lost when it is replaced by a local class vector.
- Accurate time-to-encoder alignment does not guarantee that a mean class residual is a good causal intervention.
- Hindi /TH/ worsened to 51.923% in the pilot, showing that phonetic specificity alone is not sufficient.

### 6.3 Why soft/hybrid two-pass work was stopped

The experiment brief specified that expensive automatic class prediction should proceed only if the oracle upper bound showed promise. Since the oracle method was substantially worse, the original soft/hybrid branch and its lambda sweep were stopped. This is recorded in:

- `../linguistic_steering_improvements/soft_class_aware/NOT_RUN.md` (not included in the public release)
- `../linguistic_steering_improvements/hybrid_steering/NOT_RUN.md` (not included in the public release)

This avoided turning a falsified hypothesis into an unsupported final claim.

### 6.4 AP-EMAS: successful multi-layer steering

#### Reasoning

Using alpha 5 independently at several layers would increase total intervention energy simply because more hooks are present. To make layer sets comparable, AP-EMAS assigns a declared total strength \(s\) across a set \(L\):

\[
c_l=\frac{s}{\sqrt{|L|}},\qquad H_l'=H_l+c_l\hat d_l,\qquad
\sum_{l\in L}c_l^2=s^2.
\]

Configuration selection pooled development counts across the four folds of each accent instead of trusting an unstable argmin from roughly 87 development utterances per fold.

#### Frozen choices

| Accent | Zero-based layers | Total strength |
|---|---|---:|
| Arabic | 16, 17, 18, 19 | 2.5 |
| Hindi | 16, 17, 18, 19 | 2.5 |
| Spanish | 16 | 5.0 |

#### Result

| System | WER | CER | PER | Exact |
|---|---:|---:|---:|---:|
| Global L18 | 12.986% | 6.203% | 11.941% | 1,877 |
| **AP-EMAS** | **12.107%** | **4.939%** | **11.584%** | **2,034** |

AP-EMAS improved WER by 0.879 points, a 6.77% relative reduction, with paired 95% CI `[-1.584, -0.170]`. It also fixed the global method's CER and exact-match regressions. Its PER point estimate improved, but the PER interval `[-0.983, +0.277]` crossed zero.

AP-EMAS was the first successful new activation-steering method in this project, but it still did not beat LoRA.

### 6.5 Deployable confidence-gated phonetic residual

To test whether hard oracle switching was the main problem, a deployable smoother residual was implemented. A balanced multinomial logistic classifier predicted seven phonetic classes from unmodified layer-18 states. Development class-summary accuracy was 99.22%, balanced accuracy 98.80%, and macro F1 98.95% over 6,550 examples.

The intervention retained the global direction and added only a gated class residual:

\[
r_t=\lambda g_t\left(\sum_c p(c\mid H_t)d_c-d_{global}\right).
\]

Despite excellent classifier accuracy, it obtained 13.807% WER versus 12.995% for its matched strict-global control. The +0.812-point degradation had 95% CI `[+0.356, +1.274]`. This demonstrated that class prediction accuracy is not the same as causal usefulness for ASR generation.

## 7. Exhaustive 32-layer experiment: answering the evaluation question

Every zero-based audio-encoder layer 0--31 was independently evaluated at alpha 5 on 12 strict development folds: 1,051 utterances and 9,199 reference words. Test-speaker outcomes were not used to rank the layers.

| Configuration | Development WER |
|---|---:|
| No steering | 13.969% |
| Layer 15 / block 16 | 12.730% |
| Layer 16 / block 17 | 11.969% |
| **Layer 17 / block 18** | **11.849%** |
| Original layer 18 / block 19 | 12.251% |
| Layer 19 / block 20 | 13.197% |

The exhaustive optimum is zero-based layer 17, adjacent to the earlier selected layer 18. This confirms the **mid-encoder region**, while also showing why the original layer should not be described as universally best among 32 layers.

The 12 independent small-fold winners ranged from layer 1 to layer 20. Deploying those fold-wise choices produced 14.327% held-out WER, worse than fixed layer 18 at 12.986%. The failure demonstrates selection variance: a small-fold argmin over 32 candidates overfits. This is why later methods used pooled development evidence.

The complete bar plot and raw values are:

- [`figures/all_32_layers_development_wer.png`](../results/figures/all_32_layers_development_wer.png)
- [`figures/all_32_layers_development_wer.csv`](../results/tables/all_32_layers_development_wer.csv)
- [`LAYER_SELECTION.md`](LAYER_SELECTION.md)

## 8. Additional work built on top of the mid-semester plan

### 8.1 CARTS-LoRA: routed canonical-activation transport

#### New idea

CARTS tested whether a global accent residual could be replaced by multiple input-conditioned canonicalization modes on top of LoRA. It used PCA residual representations, four unsupervised K-means modes, a multinomial router, entropy/OOD gates, an identity fallback, and energy-normalized interventions across layers 16--19.

#### Why it was attempted

The class-aware failure suggested that hand-defined broad phonetic categories were not appropriate routing units. CARTS instead learned residual modes without phone labels and used a safe identity fallback.

#### Result

| System | WER | CER | PER | Exact |
|---|---:|---:|---:|---:|
| LoRA | **8.309%** | **4.625%** | 8.849% | **2,227** |
| CARTS-LoRA | 8.324% | 4.635% | **8.845%** | 2,222 |

The +0.015 WER-point change had 95% CI `[-0.067, +0.088]`: a statistical tie, not an improvement. Only 52 of 3,762 hypotheses changed, indicating that the safety gate limited damage but also limited useful corrections. Training router accuracy was approximately 0.91--0.93, but leave-one-training-speaker-out accuracy was only approximately 0.31--0.37, exposing poor speaker transfer.

This experiment was retained as a novel negative result. The frozen selection SHA-256 is `d051ab16300a9a1e0b02c5bfd84955135a777634b0ef09e3a53f2465373598f9`.

### 8.2 LSA-LoRA: final successful model

#### Thought process

The experimental evidence consistently showed that accent-relevant transformations are depth-dependent:

- blocks 17--19 were strongest in pooled steering development results;
- late blocks could fail catastrophically;
- noisy per-fold layer selection did not generalize;
- AP-EMAS showed that stable pooled layer evidence was useful;
- CARTS showed that input routing alone was not sufficiently speaker-invariant.

Instead of injecting a residual at inference, LSA-LoRA used this depth profile as an **inductive bias for adapter capacity allocation**.

#### Architecture

LoRA was applied only to audio-encoder `q_proj` and `v_proj` modules. The adapter rank varies by depth:

| Zero-based layers | One-based blocks | Rank per q/v projection |
|---|---|---:|
| 0--7 | 1--8 | 8 |
| 8--14 | 9--15 | 12 |
| **15--20** | **16--21** | **40** |
| 21--27 | 22--28 | 12 |
| 28--31 | 29--32 | 8 |

The total per-layer rank sum is 504, compared with 512 for uniform rank-16 LoRA. Estimated trainable parameters are 2,580,480 versus approximately 2,621,440, so LSA-LoRA has about 1.6% fewer adapter parameters. Alpha equals rank in every group, keeping the LoRA scale `alpha/rank = 1`.

#### Training changes

- five epochs rather than three;
- cosine learning-rate schedule with peak `4e-5`;
- effective batch size 16: batch 4 with four accumulation steps;
- FP16 and gradient checkpointing;
- seed 1234;
- best checkpoint selected by validation loss;
- same strict speaker folds and no target-test training samples.

All 12 fold models trained successfully. Individual training times were 30.6--34.1 minutes; summed training runtime was 6.49 hours. The model was sharded across all three GPUs for each fold.

#### Development-only safe selection

Before held-out evaluation, the following rule was declared:

> Select LSA-LoRA for an accent only if pooled development word errors decrease and LSA-LoRA is no worse in at least three of four folds; otherwise fall back to uniform LoRA.

| Accent | Uniform dev errors | LSA dev errors | Non-worse folds | Selected |
|---|---:|---:|---:|---|
| Arabic | 242 | **229** | 3/4 | LSA-LoRA |
| Hindi | 171 | **159** | 3/4 | LSA-LoRA |
| Spanish | 325 | **299** | 4/4 | LSA-LoRA |

The selection file was hashed before test generation. Its SHA-256 is `7f5ca8ca251b776e1285a24b58d803461093ad2daab4b482f6af5a1b2c2ca950`.

#### Final held-out result

| Metric | Uniform LoRA | LSA-LoRA | Change |
|---|---:|---:|---:|
| WER | 8.309% | **7.823%** | **-0.486 pp; 5.85% relative** |
| CER | 4.625% | **4.353%** | -0.271 pp |
| Text-derived PER | 8.849% | **8.508%** | -0.341 pp |
| Word errors | 2,752 | **2,591** | 161 fewer |
| Exact matches | 2,227 | **2,293** | 66 more |

The paired overall WER change is `-0.486` points with 95% bootstrap CI `[-0.684, -0.305]`. The PER change is `-0.341` points with CI `[-0.502, -0.182]`. Both intervals exclude zero.

#### Per-accent held-out WER

| Accent | Uniform LoRA | LSA-LoRA | Change | 95% WER CI |
|---|---:|---:|---:|---:|
| Arabic | 9.719% | **9.103%** | -0.616 pp | `[-0.969, -0.289]` |
| Hindi | 5.571% | **5.281%** | -0.290 pp | `[-0.546, -0.045]` |
| Spanish | 9.638% | **9.085%** | -0.553 pp | `[-0.907, -0.206]` |

All three accent-level WER intervals exclude zero.

#### Speaker robustness

LSA-LoRA reduced word errors for all 12 held-out speakers. The gains were small for SKA and ASI and larger for speakers such as ABA, YBAA, SVBI, ERMS, and NJS. Exact matches do not increase for every individual speaker—for example, SKA loses three exact transcripts—but aggregate exact matches increase by 66. The correct claim is therefore consistent speaker-level WER improvement, not universal improvement in every secondary metric.

#### Phone and articulatory behavior versus LoRA

Examples of supported phone improvements include:

- Arabic /UH/: 19.71% to 17.31%; /G/: 7.74% to 6.24%; /R/: 9.01% to 7.75%;
- Hindi /OY/: 4.67% to 0.93%; /TH/: 27.48% to 25.50%; /JH/: 5.75% to 4.21%;
- Spanish /TH/: 36.27% to 34.97%; /CH/: 4.35% to 3.04%; /G/: 5.15% to 4.08%.

Remaining phone regressions include Arabic /JH/ and /TH/, Hindi /ZH/ and /UW/, and Spanish /ZH/, /OY/, and /AA/. Thus the aggregate improvement must not be described as correcting every phone.

Articulatory improvements include Arabic postalveolars/velars/approximants, Hindi affricates/labiodentals/diphthongs/dentals, and Spanish high vowels/labiodentals/fricatives. Remaining category regressions are much smaller but include Spanish low vowels and palatals.

## 9. Consolidated system comparison

| System | WER | CER | PER | Exact | Interpretation |
|---|---:|---:|---:|---:|---|
| Baseline | 14.846% | 4.706% | 14.281% | 1,976 | Unmodified Qwen2-Audio |
| Global L18 | 12.986% | 6.203% | 11.941% | 1,877 | Reproduced training-free steering |
| Adaptive alpha | 13.487% | 5.180% | 12.803% | 1,946 | Better fidelity/coverage, worse WER than global |
| AP-EMAS | **12.107%** | **4.939%** | **11.584%** | **2,034** | Successful training-free extension |
| Confidence residual | 13.807% | 6.138% | 12.539% | 1,830 | Negative deployable class-aware experiment |
| Uniform LoRA | 8.309% | 4.625% | 8.849% | 2,227 | Previous strongest trained baseline |
| CARTS-LoRA | 8.324% | 4.635% | 8.845% | 2,222 | Statistical tie/negative result |
| **LSA-LoRA** | **7.823%** | **4.353%** | **8.508%** | **2,293** | Final best system; significantly beats LoRA |

The oracle class-aware 19.348% WER is not included in this full-test table because it was evaluated on a matched 600-utterance pilot. It must not be compared numerically as if it were a 3,762-utterance full-test result.

## 10. Decision log and research thought process

| Observation | Decision | Reason |
|---|---|---|
| Global steering improved WER but worsened CER/exact matches | Test adaptive alpha | Check whether over-steering caused fidelity regressions |
| Adaptive alpha improved fidelity but not WER | Keep as trade-off, not final method | Primary metric did not improve |
| Specific phones responded differently | Test oracle class-aware steering | Directly evaluate proposal's linguistic hypothesis |
| Oracle class-aware failed by 6.974 WER points | Stop original soft/two-pass/hybrid branch | Noisy predicted classes cannot be expected to beat a failed oracle upper bound |
| Middle layers were useful but multiple hooks alter energy | Introduce energy-normalized AP-EMAS | Make layer-set comparisons fair |
| Per-fold 32-layer winners were unstable | Pool development evidence by accent | Reduce small-development-set argmin variance |
| AP-EMAS improved global steering but not LoRA | Explore adaptation on top of LoRA | Move from inference-only intervention to trainable low-rank capacity |
| Hand-defined class routing failed | Try unsupervised CARTS residual modes with safe gate | Remove dependence on broad phone labels |
| CARTS router did not transfer across speakers | Do not claim improvement | Held-out WER tied LoRA and speaker generalization was weak |
| Layer sensitivity was stable regionally | Allocate LoRA rank by depth | Use validated geometry as an architectural prior |
| LSA improved development in all accents | Freeze/hash selection, then evaluate test | Preserve test independence |
| LSA significantly improved WER/PER/CER | Retain as final best model | Improvement is consistent, parameter-matched, and statistically supported |

## 11. Failure cases and negative results

### 11.1 Global steering

- improved only 7/12 speakers;
- raised CER from 4.706% to 6.203%;
- reduced exact matches by 99;
- Hindi WER improvement was smaller and statistically inconclusive at the accent level;
- some phone-level errors worsened under the same global vector.

### 11.2 Adaptive alpha

- did not beat fixed alpha 5 on WER;
- recovered CER and exact matches but gave back some WER/PER benefit;
- demonstrates that optimizing one metric can trade against another.

### 11.3 Oracle class-aware

- failed on all primary and supporting metrics;
- class vectors were not sufficiently distinct;
- hard local vector replacement removed useful global context;
- caused severe key-phone failures.

### 11.4 Confidence-gated residual

- high class accuracy did not translate into improved decoding;
- frame classification is a predictive task, while activation intervention is a causal-control task;
- significantly degraded WER versus matched global steering.

### 11.5 Per-fold best-layer selection

- selected widely varying layers because each fold had a small development set;
- held-out WER was worse than fixed layer 18;
- confirms that exhaustive search without stable pooling can overfit.

### 11.6 CARTS

- residual modes fit training pairs but transferred poorly to unseen speakers;
- the safety gate limited changed hypotheses to 52/3,762;
- final result was a statistical tie, not an improvement.

### 11.7 LSA-LoRA remaining errors

- 109 utterances degraded relative to uniform LoRA, although 205 improved and 3,448 were unchanged;
- some individual phones and articulatory categories still regress;
- one speaker can gain in WER while losing some exact matches;
- the method improves robustness but does not solve accent variation completely.

## 12. Code and engineering changes

### 12.1 Dataset/setup changes

- `dataset/download_scripts/download_vctk.sh`: resumable download, checksum validation, safe extraction, and layout links.
- `dataset/vctk_dataset.py`: JSON construction no longer requires PyTorch or eager feature caching.
- `finetune/prepare_steering_aligned_data.py`: creates output parent directories safely.
- `tools/validate_datasets.py`: validates raw layouts, metadata, audio paths, IDs, counts, accents, and speakers.
- `tools/resume_vctk_ranges.sh` and `tools/finalize_vctk_ranges.sh`: safe resumable ranged download and byte-exact reconstruction.

### 12.2 Model training/evaluation changes

- `finetune/train.py`:
  - tokenization-stable transcript suffix to prevent prompt-colon leakage into labels;
  - offline/local model loading and three-GPU `device_map`/`max_memory` support;
  - configurable FP16/BF16, gradient checkpointing, schedulers, max steps, reporting, and final evaluation;
  - per-GPU peak-memory logging.
- `finetune/evaluate.py`:
  - same local/sharded loading support;
  - configurable sample limit and generation length;
  - safe result filenames for fold keys.
- `finetune/lora_utils.py`:
  - audio-tower-only target regex;
  - layer-group-specific PEFT rank/alpha patterns;
  - support for uniform and sensitivity-allocated LoRA.

### 12.3 New experiment/evaluation code

The `evaluation/` directory now contains scripts for:

- baseline and global steering evaluation;
- adaptive alpha;
- oracle and predicted class-aware steering;
- strict multi-layer and accent-pooled multi-layer evaluation;
- all-32-layer diagnosis;
- residual classifier evaluation;
- CARTS preparation, transport, evaluation, and robustness analysis;
- LSA-LoRA development evaluation, frozen selection, and finalization;
- final WER/CER/PER, speaker, phone, articulatory, manual-event, formant, and plotting analyses.

### 12.4 Reproducible LSA-LoRA execution

- config: [`../../finetune/config/l2arctic_layer_sensitivity_lora_2080ti.yaml`](../finetune/config/l2arctic_layer_sensitivity_lora_2080ti.yaml)
- 12-fold trainer: [`../../finetune/scripts/run_l2arctic_lsa_lora_2080ti.sh`](../finetune/scripts/run_l2arctic_lsa_lora_2080ti.sh)
- selector: [`../../evaluation/select_lsa_lora.py`](../evaluation/select_lsa_lora.py)
- finalizer: [`../../evaluation/finalize_lsa_lora.sh`](../evaluation/finalize_lsa_lora.sh)

The runners skip complete artifacts, making interrupted experiments resumable.

## 13. Leakage prevention and statistical controls

- Target speakers and target sentences are excluded from fitting and selection.
- Development data, not test WER, chooses configurations.
- Frozen selection JSON files are saved and hashed before held-out generation.
- Raw predictions are retained separately from selected-system outputs.
- Corpus WER uses total word edits divided by total reference words.
- Confidence intervals use 5,000 paired utterance bootstrap replicates with fixed seed 1234.
- PER is text-derived from canonical TextGrid phones and CMUdict pronunciations of ASR hypotheses; it is not direct acoustic phone recognition.
- Pilot and full-test results are kept separate.
- Negative experiments remain in the report rather than being silently discarded.

## 14. Novelty and defensible claims

### 14.1 AP-EMAS claim

AP-EMAS combines leakage-free accent-pooled selection with energy-normalized multi-layer activation steering. It significantly improves the reproduced global steering method without updating Qwen2-Audio weights. It does not beat LoRA.

### 14.2 LSA-LoRA claim

LSA-LoRA converts development-only activation-layer sensitivity into a depth-dependent LoRA capacity allocation while keeping the total rank/parameter budget slightly below uniform LoRA. On the strict held-out union, it significantly improves WER, PER, CER, word-error count, and exact matches over uniform LoRA, with WER improvements in every accent and every held-out speaker.

This is a defensible course-project novelty. It should not be described as proven state of the art outside this dataset or as a universally established new architecture without comparison to more external baselines.

## 15. Limitations and claim boundaries

1. LSA-LoRA was evaluated on L2-ARCTIC Arabic, Hindi, and Spanish; cross-corpus VCTK generalization remains future work.
2. LSA-LoRA changed both rank allocation and the training schedule: five-epoch cosine `4e-5` versus the earlier uniform LoRA's three-epoch linear `5e-5`. The improvement therefore belongs to the complete LSA-LoRA recipe; a schedule-matched uniform control is still needed to attribute the entire gain specifically to rank allocation.
3. Development and test splits are strict, but the overall project developed methods sequentially after observing earlier system-level results. The experiment history is reported openly.
4. PER is text-derived and depends on CMUdict pronunciation choice.
5. Manual pronunciation annotations cover 552 of 3,762 utterances.
6. Bootstrap intervals are utterance-paired; a speaker-cluster bootstrap would be an additional conservative check with only 12 speakers.
7. The exact mid-semester two-pass forced-alignment and combined class-aware methods were stopped after the oracle failure and must not be listed as completed systems.
8. CARTS is a negative result and must not be described as outperforming LoRA.
9. LSA-LoRA does not improve every utterance, phone, category, or exact-match count at every speaker.

## 16. What is complete and what remains

### Complete

- dataset/model/environment preparation;
- baseline, global steering, and uniform LoRA reproduction;
- strict 12-fold evaluation;
- phonetic, articulatory, speaker, manual-event, formant, and data-efficiency analysis;
- adaptive alpha and oracle class-aware tests;
- multi-layer AP-EMAS and full-test analysis;
- deployable confidence-residual negative experiment;
- all-32-layer plot and held-out negative control;
- CARTS negative experiment and robustness analysis;
- 12 LSA-LoRA fold trainings;
- frozen development selection and hash;
- held-out LSA-LoRA predictions;
- final paired WER/PER intervals and linguistic breakdowns.

### Still valuable as future work

- schedule-matched uniform LoRA retraining;
- VCTK or another external-corpus LSA-LoRA evaluation;
- speaker-cluster bootstrap or more held-out speakers;
- explicit ablation of each LSA rank group;
- a smooth learned intervention objective trained for downstream ASR rather than phonetic classification accuracy;
- error-aware routing that is validated for causal intervention, not only class prediction.

## 17. Artifact map

### Primary reports

- `FINAL_REPORT.md` (not included in the public release): steering-focused final report.
- [`LSA_LORA_METHOD.md`](LSA_LORA_METHOD.md): LSA-LoRA architecture and protocol.
- [`CARTS_ASR_REPORT.md`](CARTS_ASR_REPORT.md): CARTS method and negative result.
- [`LAYER_SELECTION.md`](LAYER_SELECTION.md): exhaustive 32-layer evidence.
- [`PROTOCOL.md`](PROTOCOL.md): frozen evaluation protocol.
- [`REPRODUCE.md`](REPRODUCE.md): reproduction commands.

### Final numerical evidence

- [`analysis/system_summary.csv`](../results/tables/system_summary.csv): all system metrics.
- [`analysis/final_paired_comparisons.csv`](../results/tables/final_paired_comparisons.csv): paired confidence intervals.
- [`analysis/per_speaker_metrics.csv`](../results/tables/per_speaker_metrics.csv): all speaker metrics.
- [`analysis/phone_error_deltas_lsa_lora_vs_lora.csv`](../results/tables/phone_error_deltas_lsa_lora_vs_lora.csv): final phone changes.
- [`analysis/articulatory_error_deltas_lsa_lora_vs_lora.csv`](../results/tables/articulatory_error_deltas_lsa_lora_vs_lora.csv): final articulatory changes.
- `analysis/per_utterance.jsonl` (not included in the public release): joined utterance-level evidence.

### Frozen selections

- [`../finetune/l2arctic_layer_sensitivity_lora_heldout/frozen_selection_before_test.json`](../results/selections/lsa_lora_frozen_selection.json)
- [`../carts_asr/frozen_selection_before_test.json`](../results/selections/carts_frozen_selection.json)

### Figures

- [`figures/all_32_layers_development_wer.png`](../results/figures/all_32_layers_development_wer.png)
- [`figures/lsa_layer_sensitivity_rank_allocation.png`](../results/figures/lsa_layer_sensitivity_rank_allocation.png)
- [`figures/final_wer_cer_per_comparison.png`](../results/figures/final_wer_cer_per_comparison.png)
- [`figures/multilayer_development_ablation.png`](../results/figures/multilayer_development_ablation.png)
- [`figures/previous_phone_regressions.png`](../results/figures/previous_phone_regressions.png)
- [`figures/residual_classifier_confusion.png`](../results/figures/residual_classifier_confusion.png)

## 18. Final conclusion

The project did more than reproduce the paper. It established where global activation steering helps and fails, tested the proposal's phonetic conditioning hypothesis, recorded negative evidence rather than hiding it, developed a successful energy-normalized multi-layer steering method, answered the all-32-layer selection question, and converted that evidence into a parameter-matched layer-sensitive LoRA model.

The final strongest result is LSA-LoRA: **7.823% WER versus 8.309% for uniform LoRA**, a **5.85% relative WER reduction**, with paired 95% CI `[-0.684, -0.305]`, 161 fewer word errors, and 66 additional exact transcripts. The result is consistent across Arabic, Hindi, Spanish, and all 12 held-out speakers.

The scientifically honest narrative is equally important: adaptive alpha, oracle class-aware steering, the confidence residual, fold-wise best-layer selection, and CARTS did not become positive final methods. Their failures directly shaped the successful design.
