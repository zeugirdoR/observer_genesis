#!/bin/bash
#SBATCH -J math_cutoff
#SBATCH -o logs/math_%x_%j.out
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:55:00
#SBATCH -A TG-NAIRR260323
# sbatch --export=ALL,DO=trial,TEMP=1.4 scripts/run_vista_math_cutoff.slurm      (a run goes on from its last finished batch)
set -euo pipefail
module load gcc cuda python3
source /work/11759/crodriguez3/vista/droplet/venv/bin/activate
export HF_HOME=/scratch/11759/crodriguez3/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
cd /work/11759/crodriguez3/vista/math_cutoff
date; cat COMMIT; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -u experiments/math_cutoff.py "$DO" --model Qwen/Qwen2.5-7B-Instruct --temp "$TEMP" --out "experiments/math_${DO}_7B_T${TEMP}${PART:+_$PART}.json" ${EXTRA:-}
date
