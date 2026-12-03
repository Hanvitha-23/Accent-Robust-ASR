# Model checkpoints

The final release contains 12 fold-specific LSA-LoRA adapters: four held-out-speaker folds for each of Arabic, Hindi, and Spanish. Each adapter is approximately 10 MB. The Qwen2-Audio-7B base checkpoint is not redistributed.

- Base model: <https://huggingface.co/Qwen/Qwen2-Audio-7B>
- Project adapters: https://huggingface.co/Hanvitha-51/lsa-lora-qwen2-audio

Expected adapter paths:

```text
adapters/arabic_fold1 ... arabic_fold4
adapters/hindi_fold1  ... hindi_fold4
adapters/spanish_fold1 ... spanish_fold4
```

Each directory contains `adapter_model.safetensors`, `adapter_config.json`, `train_results.json`, and `trainer_state.json`. Verify downloads using `SHA256SUMS.txt` from the Hugging Face repository.

