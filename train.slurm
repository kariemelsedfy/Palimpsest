#!/bin/bash
#SBATCH --job-name=pal-train
# 'mixed' = same Pro 6000 nodes as 'gpu' without its 4-CPU/40G cap. Per-user limit: 2 Pro 6000 at a time.
#SBATCH --partition=mixed
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --output=/mnt/hpc/tmp/kelsedfy/palimpsest/logs/train-%x-%j.out
# Usage: sbatch --job-name=t-8b-base --export=ALL,MODEL=Qwen/Qwen3-8B-Base,NAME=qwen3-8b-base,MICRO=4,DATA=data_run2 train.slurm
set -euo pipefail
ROOT=/mnt/hpc/tmp/kelsedfy/palimpsest
export HOME=$ROOT/home HF_HOME=$ROOT/hf TMPDIR=$ROOT/tmp XDG_CACHE_HOME=$ROOT/cache TRITON_CACHE_DIR=$ROOT/cache/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $HOME; source $ROOT/venv/bin/activate; cd $ROOT
python train.py --model "$MODEL" --data "${DATA:-data}" --out "ckpt/${NAME}" --micro "${MICRO:-4}" ${EXTRA:-}
