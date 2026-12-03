# Exhaustive Audio-Encoder Layer Selection

## Question answered

The original paper-style experiment searched only zero-based layers 15--19 and selected layer 18 at alpha 5. This file records the later exhaustive answer to the mid-evaluation question: how does that choice compare with every audio-encoder block?

## Protocol

- All zero-based layers 0--31 were evaluated independently at alpha 5.
- Steering directions and candidates obey the same speaker/sentence exclusions as the strict experiments.
- The diagnostic covers 12 development folds, 1,051 utterances, and 9,199 reference words.
- Corpus word-error counts are pooled across folds for the main 32-bar comparison.
- No held-out target-speaker result is used to rank layers.

## Pooled development result

| Configuration | Pooled development WER |
|---|---:|
| No steering (alpha 0) | 13.969% |
| Zero-based layer 15 / block 16 | 12.730% |
| Zero-based layer 16 / block 17 | 11.969% |
| **Zero-based layer 17 / block 18** | **11.849%** |
| Original zero-based layer 18 / block 19 | 12.251% |
| Zero-based layer 19 / block 20 | 13.197% |

The exhaustive pooled optimum is therefore block 18, adjacent to the earlier block-19 result. It improves pooled development WER by 0.402 points relative to block 19 and by 2.120 points relative to no steering. The complete values for all 32 blocks are in `figures/all_32_layers_development_wer.csv`; the corresponding bar plot is `figures/all_32_layers_development_wer.png`.

## Per-fold selection and negative held-out control

The 12 small-fold winners are zero-based layers 14, 17, 9, 18 (Arabic); 15, 8, 17, 17 (Hindi); and 16, 20, 1, 15 (Spanish). Their wide range indicates selection variance. Applying those independently selected layers to the held-out speakers yields:

| System | Test WER | CER | Exact matches |
|---|---:|---:|---:|
| No steering | 14.846% | 4.706% | 1,976 |
| Fixed original zero-based layer 18 | **12.986%** | 6.203% | 1,877 |
| Per-fold exhaustive winner | 14.327% | **5.504%** | **1,896** |

Thus exhaustive search does not justify selecting a different argmin from each roughly 87-utterance fold. The reliable conclusion is regional: mid-encoder blocks 17--19 are strongest under pooled validation. The primary AP-EMAS result instead pools development evidence by accent and normalizes multi-layer intervention energy; it obtains 12.107% test WER.

## Artifact map

- `all_layer_global/multilayer_selection.json`: all 384 development condition summaries and fold choices.
- `all_layer_global/summary.json`: complete exploratory held-out summary.
- `all_layer_global/per_accent_results.csv`: accent-level held-out results.
- `all_layer_global/multilayer_results.csv`: fold-level held-out results.
- `all_layer_global/split_evidence.json`: leakage checks.
- `all_layer_global/run_manifest.json`: model, candidates, device map, timing, and software versions.
