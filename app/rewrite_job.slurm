#!/bin/bash
#SBATCH --job-name=pal-rewrite
#SBATCH --partition=mixed
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
# Submitted by app/server.py:  sbatch --export=ALL,ROOT=<cluster dir>,JOB=<job id> rewrite_job.slurm
# Reads $ROOT/jobs/$JOB/in.jsonl, writes out.jsonl and then the file DONE.
set -euo pipefail
: "${ROOT:?}" "${JOB:?}"
export HOME=$ROOT/home HF_HOME=$ROOT/hf TMPDIR=$ROOT/tmp XDG_CACHE_HOME=$ROOT/cache HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT=$ROOT/cache/vllm VLLM_CONFIG_ROOT=$ROOT/config/vllm TORCH_HOME=$ROOT/cache/torch TRITON_CACHE_DIR=$ROOT/cache/triton
mkdir -p "$HOME" "$TMPDIR" "$VLLM_CACHE_ROOT" "$VLLM_CONFIG_ROOT" "$TORCH_HOME" "$TRITON_CACHE_DIR"
source "$ROOT/venv/bin/activate"; module load cuda-12.9.1 || true; cd "$ROOT"
# vllm can exit with an error code while shutting down after the work is done, so judge by the output file
python rewrite.py --base Qwen/Qwen3-8B --adapter ckpt/qwen3-8b-instruct/best \
  --input "jobs/$JOB/in.jsonl" --out "jobs/$JOB/out.jsonl" || echo "rewrite.py exit code $?"
[ -s "jobs/$JOB/out.jsonl" ] && echo finished > "jobs/$JOB/DONE"
exit 0
