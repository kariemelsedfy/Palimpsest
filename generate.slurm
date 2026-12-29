#!/bin/bash
#SBATCH --job-name=bland
#SBATCH --partition=gpu
#SBATCH --gres=gpu:pro6000:1
#SBATCH --array=0-2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/hpc/tmp/kelsedfy/palimpsest/logs/bland-%A_%a.out
# Writer models, one per array task (three different families, all open, <= 30B, no login needed).
# Usage:  sbatch generate.slurm                          full run
#         sbatch --export=ALL,LIMIT=20 generate.slurm     20-chunk test, writes to raw_test/
MODELS=(
  "Qwen/Qwen3-14B"
  "mistralai/Mistral-Small-3.2-24B-Instruct-2506"
  "microsoft/phi-4"
)

set -euo pipefail
ROOT=/mnt/hpc/tmp/kelsedfy/palimpsest
export HF_HOME=$ROOT/hf TMPDIR=$ROOT/tmp
source $ROOT/venv/bin/activate
module load cuda-12.9.1 || true
cd "$ROOT"

EXTRA=""; OUT=raw
if [[ -n "${LIMIT:-}" ]]; then EXTRA="--limit $LIMIT"; OUT=raw_test; fi

# If the job is stopped, submit it again: finished work is skipped.
python make_pairs.py generate --chunks chunks.jsonl --out-dir "$OUT" $EXTRA \
  --model "${MODELS[$SLURM_ARRAY_TASK_ID]}" \
  --writer "$SLURM_ARRAY_TASK_ID" \
  --num-writers "${#MODELS[@]}"
