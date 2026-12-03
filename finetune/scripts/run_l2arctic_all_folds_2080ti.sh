#!/usr/bin/env bash
set -euo pipefail

finetune_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_dir="$(cd "${finetune_dir}/.." && pwd)"
python_bin="${repo_dir}/.conda-qwen/bin/python"
config_path="${finetune_dir}/config/l2arctic_all_layers_2080ti.yaml"
output_base="${repo_dir}/experiment_outcome/finetune/l2arctic_all_layers_2080ti"

fold_keys=(
  arabic/leave_both_fold1 arabic/leave_both_fold2
  arabic/leave_both_fold3 arabic/leave_both_fold4
  hindi/leave_both_fold1 hindi/leave_both_fold2
  hindi/leave_both_fold3 hindi/leave_both_fold4
  spanish/leave_both_fold1 spanish/leave_both_fold2
  spanish/leave_both_fold3 spanish/leave_both_fold4
)

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

cd "${finetune_dir}"
for fold_key in "${fold_keys[@]}"; do
  accent="${fold_key%%/*}"
  fold_number="${fold_key##*fold}"
  label="${accent}_fold${fold_number}"
  output_dir="${output_base}/${label}"
  result_label="${fold_key//\//__}"
  eval_file="${output_dir}/eval_full/eval_${result_label}_finetuned.json"

  if [[ -s "${output_dir}/adapter_model.safetensors" && -s "${output_dir}/train_results.json" ]]; then
    echo "[skip train] ${fold_key}"
  else
    echo "[train] ${fold_key} -> ${output_dir}"
    "${python_bin}" train.py \
      --config "${config_path}" \
      --accent "${fold_key}" \
      --output_dir "${output_dir}"
  fi

  if [[ -s "${eval_file}" ]]; then
    echo "[skip eval] ${fold_key}"
  else
    echo "[eval] ${fold_key}"
    "${python_bin}" evaluate.py \
      --config "${config_path}" \
      --accent "${fold_key}" \
      --adapter_path "${output_dir}" \
      --output_dir "${output_dir}/eval_full" \
      --batch_size 4 \
      --max_new_tokens 50
  fi
done

echo "All L2-Arctic folds trained and evaluated."
