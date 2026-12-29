#!/bin/bash
#SBATCH --job-name=pal-filter
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/hpc/tmp/kelsedfy/palimpsest/logs/filter-%j.out
# Filter bland/original pairs (incl. embedding meaning check) and run the rhythm check. CPU only.
set -euo pipefail
ROOT=/mnt/hpc/tmp/kelsedfy/palimpsest
export HOME=$ROOT/home HF_HOME=$ROOT/hf TMPDIR=$ROOT/tmp XDG_CACHE_HOME=$ROOT/cache
mkdir -p $HOME
source $ROOT/venv/bin/activate
cd $ROOT
python make_pairs.py filter --raw-dir ${RAW_DIR:-raw} --out-dir ${DATA_DIR:-data} --val-books davinci --test-books judas
echo "=============== rhythm check"
python rhythm.py check --real ${DATA_DIR:-data}/test.jsonl:target --other ${DATA_DIR:-data}/test.jsonl:input
