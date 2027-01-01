#!/bin/bash
#SBATCH -J attention
#SBATCH -o logs/attention_%j.out
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:55:00
#SBATCH -A TG-NAIRR260323
# sbatch --export=ALL,RUNS="softmax:100:0.0006:--tune softmax:100:0.0012:--tune" scripts/run_vista_attention.slurm
# Each run is attention:seed:learning rate[:extra options, with commas for spaces]. Runs go one after the other; a finished run is not repeated.
set -euo pipefail
module load gcc cuda python3
source /work/11759/crodriguez3/vista/droplet/venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
cd /work/11759/crodriguez3/vista/attention
date; cat COMMIT; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; sha256sum experiments/attention_test.py ATTENTION_TEST_PLAN.md
for r in $RUNS; do
  IFS=: read -r attn seed lr extra <<< "$r"; extra="${extra//,/ }"; tag="${attn}_s${seed}_lr${lr}"; [[ "$extra" == *--tune* ]] && tag="tune_$tag"; [[ "$extra" == *--window* ]] && tag="${tag}_w${extra##*--window }"; tag="${tag// /}"
  [ -e "runs/$tag.json" ] && { echo "skip $tag"; continue; }
  python3 -u experiments/attention_test.py train --attn "$attn" --seed "$seed" --lr "$lr" --out "runs/$tag" $extra
done
date
