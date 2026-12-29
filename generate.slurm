#!/bin/bash
#SBATCH --job-name=bland
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=bland-%A_%a.out
# Add your cluster's partition, and whatever it needs to pick an RTX PRO 6000 node.

# Three writer models from different families. Fill in the exact names or local paths.
MODELS=(
  "FILL_IN_MODEL_1"
  "FILL_IN_MODEL_2"
  "FILL_IN_MODEL_3"
)

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# Activate the environment that has vllm installed here.

# If the job is stopped, submit it again: finished work is skipped.
python make_pairs.py generate \
  --model "${MODELS[$SLURM_ARRAY_TASK_ID]}" \
  --writer "$SLURM_ARRAY_TASK_ID" \
  --num-writers "${#MODELS[@]}"
