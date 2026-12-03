# LSA-LoRA: Layer-Sensitivity-Allocated Adaptation

## Motivation

Uniform rank-16 LoRA is the strongest completed baseline, but it assigns the same capacity to every one of the 32 audio-encoder blocks. The strict all-layer activation scan shows that accent canonicalization is strongly depth dependent: the best single intervention is one-based block 18, neighboring mid-encoder blocks are consistently useful, and some early/late interventions degrade WER. LSA-LoRA uses this development-only geometry as an inductive bias for parameter allocation.

## Architecture

LSA-LoRA adapts only the audio encoder's query and value projections. LoRA scale is kept at `alpha/rank = 1` in every group.

| Zero-based layers | One-based blocks | Rank per q/v projection |
|---|---|---:|
| 0--7 | 1--8 | 8 |
| 8--14 | 9--15 | 12 |
| **15--20** | **16--21** | **40** |
| 21--27 | 22--28 | 12 |
| 28--31 | 29--32 | 8 |

The sum of per-layer ranks is 504, compared with 512 for uniform rank-16 over 32 layers. This gives 2,580,480 trainable parameters versus approximately 2,621,440 for uniform LoRA: LSA-LoRA has about 1.6% fewer trainable parameters, so improvement cannot be attributed to a larger adapter budget.

## Training

- five epochs, cosine learning-rate schedule, peak learning rate 4e-5;
- effective batch size 16 (batch 4, four-step gradient accumulation);
- FP16 with gradient checkpointing;
- fixed seed 1234 and identical strict speaker folds;
- best checkpoint chosen by validation loss within each fold;
- target speaker and held-out test utterances excluded from training.

The original uniform LoRA was trained for three epochs with a linear schedule at 5e-5. Retained-checkpoint generation confirms epoch 3 improves development WER over epoch 2 in all accents, motivating the longer schedule rather than assuming the earlier training had converged.

## Predeclared safe selection

The accent-level deployment rule was written before LSA development results were available. For an accent, LSA-LoRA is selected only when:

1. pooled development word errors are lower than uniform LoRA; and
2. LSA-LoRA is no worse in at least three of the four development folds.

Otherwise the deployed system falls back to uniform LoRA. The selection JSON is SHA-256 hashed before held-out test generation. Raw LSA predictions are retained separately, allowing the report to distinguish the new adapter from the safety selector.

## Claim boundary

LSA-LoRA is a geometry-guided training method, whereas AP-EMAS is parameter-free inference-time steering and CARTS is a routed activation transport experiment. Their claims and parameter budgets are reported separately. Final performance and uncertainty will be filled from the frozen evaluation artifacts rather than anticipated here.
