#!/bin/bash
#SBATCH --job-name=pal-dl
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/hpc/tmp/kelsedfy/palimpsest/logs/dl-%j.out
# Download model weights (weights only; no book text) into the scratch HF cache.
# Usage: sbatch download_models.slurm  Org/Model [Org/Model ...]
set -euo pipefail
ROOT=/mnt/hpc/tmp/kelsedfy/palimpsest
export HF_HOME=$ROOT/hf TMPDIR=$ROOT/tmp
source $ROOT/venv/bin/activate
for m in "$@"; do
  echo "== $m"; hf download "$m" --exclude "*.pth" --exclude "original/*" --exclude "consolidated*" --exclude "*.gguf"
done
du -sh $HF_HOME
