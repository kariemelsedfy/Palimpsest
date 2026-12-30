#!/bin/bash
#SBATCH --job-name=pal-rewrite
#SBATCH --partition=mixed
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/hpc/tmp/kelsedfy/palimpsest/logs/rewrite-%x-%j.out
# sbatch --job-name=rw-8b-base --export=ALL,MODEL=Qwen/Qwen3-8B-Base,NAME=qwen3-8b-base eval_rewrite.slurm
set -euo pipefail
ROOT=/mnt/hpc/tmp/kelsedfy/palimpsest
export HOME=$ROOT/home HF_HOME=$ROOT/hf TMPDIR=$ROOT/tmp XDG_CACHE_HOME=$ROOT/cache
export VLLM_CACHE_ROOT=$ROOT/cache/vllm VLLM_CONFIG_ROOT=$ROOT/config/vllm TORCH_HOME=$ROOT/cache/torch TRITON_CACHE_DIR=$ROOT/cache/triton
mkdir -p $HOME; source $ROOT/venv/bin/activate; module load cuda-12.9.1 || true; cd $ROOT
mkdir -p eval/$NAME
python rewrite.py --base "$MODEL" --adapter ckpt/$NAME/best --input eval/all_in.jsonl \
  --out eval/$NAME/best8.jsonl --out-single eval/$NAME/single.jsonl
