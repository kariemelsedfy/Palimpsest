#!/bin/bash
#SBATCH --job-name=bland
# 'mixed' = same Pro 6000 nodes as 'gpu', but 'gpu' caps us at 4 CPUs + 40G RAM total.
#SBATCH --partition=mixed
#SBATCH --gres=gpu:pro6000:1
# Per-user limit is 2 Pro 6000 GPUs at a time, so run at most 2 tasks at once.
#SBATCH --array=0-2%2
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
# Home is over quota: point HOME and every cache/config dir at scratch (also keeps cleanup to one rm -rf).
export HOME=$ROOT/home; mkdir -p $HOME
export XDG_CACHE_HOME=$ROOT/cache XDG_CONFIG_HOME=$ROOT/config
export VLLM_CACHE_ROOT=$ROOT/cache/vllm VLLM_CONFIG_ROOT=$ROOT/config/vllm
export TORCH_HOME=$ROOT/cache/torch TRITON_CACHE_DIR=$ROOT/cache/triton TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor
mkdir -p $XDG_CACHE_HOME $XDG_CONFIG_HOME
source $ROOT/venv/bin/activate
module load cuda-12.9.1 || true
cd "$ROOT"

# OUT_DIR: use a fresh name for each run (the cluster filesystem caches deleted/renamed dir names on compute nodes).
EXTRA=""; OUT=${OUT_DIR:-raw}
if [[ -n "${LIMIT:-}" ]]; then EXTRA="--limit $LIMIT"; OUT=raw_test; fi

# If the job is stopped, submit it again: finished work is skipped.
python make_pairs.py generate --chunks chunks.jsonl --out-dir "$OUT" $EXTRA \
  --model "${MODELS[$SLURM_ARRAY_TASK_ID]}" \
  --writer "$SLURM_ARRAY_TASK_ID" \
  --num-writers "${#MODELS[@]}"
