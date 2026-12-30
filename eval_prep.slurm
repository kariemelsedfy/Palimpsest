#!/bin/bash
#SBATCH --job-name=pal-prep
#SBATCH --partition=mixed
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/hpc/tmp/kelsedfy/palimpsest/logs/evalprep-%j.out
# Step 6/7 inputs: held-out bland passages, 50 fresh LLM passages, the prompted-LLM baseline for both.
set -euo pipefail
ROOT=/mnt/hpc/tmp/kelsedfy/palimpsest
export HOME=$ROOT/home HF_HOME=$ROOT/hf TMPDIR=$ROOT/tmp XDG_CACHE_HOME=$ROOT/cache
export VLLM_CACHE_ROOT=$ROOT/cache/vllm VLLM_CONFIG_ROOT=$ROOT/config/vllm TORCH_HOME=$ROOT/cache/torch TRITON_CACHE_DIR=$ROOT/cache/triton
mkdir -p $HOME; source $ROOT/venv/bin/activate; module load cuda-12.9.1 || true; cd $ROOT
mkdir -p eval; D=${DATA_DIR:-data_run2}
python evaluate.py prep-heldout --data $D --out eval/heldout.jsonl
python baseline.py fresh --model Qwen/Qwen3-14B --out eval/fresh.jsonl
python - <<'PY'
import json
rows=[json.loads(l) for f in ("eval/heldout.jsonl","eval/fresh.jsonl") for l in open(f)]
with open("eval/all_in.jsonl","w") as o:
    for r in rows: o.write(json.dumps({"id":r["id"],"text":r["text"]})+"\n")
print(len(rows),"passages in eval/all_in.jsonl")
PY
python baseline.py prompted --model Qwen/Qwen3-14B --input eval/all_in.jsonl --out eval/prompted.jsonl
