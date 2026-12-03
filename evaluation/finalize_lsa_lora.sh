#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${repo_dir}/.conda-qwen/bin/python"
adapter_root="${repo_dir}/experiment_outcome/finetune/l2arctic_layer_sensitivity_lora_2080ti"
development_root="${repo_dir}/experiment_outcome/finetune/l2arctic_layer_sensitivity_lora_development"
heldout_root="${repo_dir}/experiment_outcome/finetune/l2arctic_layer_sensitivity_lora_heldout"

for accent in arabic hindi spanish; do
  for fold in 1 2 3 4; do
    test -s "${adapter_root}/${accent}_fold${fold}/adapter_model.safetensors"
    test -s "${adapter_root}/${accent}_fold${fold}/train_results.json"
  done
done

cd "${repo_dir}"
PYTHONPATH=evaluation "${python_bin}" evaluation/evaluate_lora_checkpoint_development.py \
  --epoch 0 --lora-root "${adapter_root}" --output "${development_root}" --batch-size 12

PYTHONPATH=evaluation "${python_bin}" evaluation/select_lsa_lora.py \
  --lsa "${development_root}" \
  --output "${heldout_root}/frozen_selection_before_test.json"

# Selection is now immutable and hashed; raw LSA outputs for every accent are
# retained as a diagnostic while the primary lsa_lora system applies the
# predeclared uniform-LoRA fallback from the frozen manifest.
PYTHONPATH=evaluation "${python_bin}" evaluation/evaluate_lora_checkpoint_development.py \
  --epoch 0 --lora-root "${adapter_root}" --output "${heldout_root}" \
  --split test --allow-heldout-test --batch-size 12

PYTHONPATH=evaluation "${python_bin}" evaluation/analyze_final_project.py --bootstrap 5000
PYTHONPATH=evaluation "${python_bin}" evaluation/summarize_final_speakers.py
PYTHONPATH=evaluation "${python_bin}" evaluation/summarize_final_linguistic_deltas.py
PYTHONPATH=evaluation "${python_bin}" evaluation/plot_final_project.py
