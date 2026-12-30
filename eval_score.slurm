#!/bin/bash
#SBATCH --job-name=pal-score
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/mnt/hpc/tmp/kelsedfy/palimpsest/logs/score-%j.out
set -euo pipefail
ROOT=/mnt/hpc/tmp/kelsedfy/palimpsest
export HOME=$ROOT/home HF_HOME=$ROOT/hf TMPDIR=$ROOT/tmp XDG_CACHE_HOME=$ROOT/cache
mkdir -p $HOME; source $ROOT/venv/bin/activate; cd $ROOT
for NAME in qwen3-8b-base qwen3-8b-instruct qwen25-32b-base; do
  echo "################ $NAME"
  python evaluate.py score --report eval/report_$NAME.json \
    --set heldout=eval/heldout.jsonl:eval/prompted.jsonl,eval/$NAME/single.jsonl,eval/$NAME/best8.jsonl \
    --set fresh=eval/fresh.jsonl:eval/prompted.jsonl,eval/$NAME/single.jsonl,eval/$NAME/best8.jsonl
done
