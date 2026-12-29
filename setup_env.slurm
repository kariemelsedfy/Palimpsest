#!/bin/bash
#SBATCH --job-name=pal-setup
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/mnt/hpc/tmp/kelsedfy/palimpsest/logs/setup-%j.out
# One-time: build the Python environment for generation (vllm) and training under the Palimpsest scratch dir.
# Everything lives in $ROOT so cleanup is `rm -rf $ROOT`. Home is over quota; do not install there.
set -euo pipefail
ROOT=/mnt/hpc/tmp/kelsedfy/palimpsest
export HF_HOME=$ROOT/hf PIP_CACHE_DIR=$ROOT/pipcache TMPDIR=$ROOT/tmp
mkdir -p $ROOT/{hf,pipcache,tmp,logs}
module load python3.12
python3 -m venv $ROOT/venv
source $ROOT/venv/bin/activate
pip install -U pip wheel
pip install vllm sentence-transformers          # brings a CUDA 12.8+ torch that supports Blackwell
pip install peft accelerate datasets
python - <<'PY'
import torch, vllm, transformers, peft, sentence_transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__,
      "transformers", transformers.__version__, "peft", peft.__version__)
PY
