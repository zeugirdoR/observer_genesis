#!/bin/bash
#SBATCH -J smooth_cutoff
#SBATCH -o logs/cutoff_%x_%j.out
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:45:00
#SBATCH -A TG-NAIRR260323
# sbatch -p gh-dev --export=ALL,TEMP=1.4 scripts/run_vista_smooth_cutoff.slurm      (the run resumes from the last finished arm)
set -euo pipefail
module load gcc cuda python3
source /work/11759/crodriguez3/vista/droplet/venv/bin/activate
export HF_HOME=/scratch/11759/crodriguez3/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
cd /work/11759/crodriguez3/vista/smooth_cutoff
date; cat COMMIT; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -z "${CHECK:-}" ] || python3 -u experiments/smooth_cutoff.py check --model Qwen/Qwen2.5-7B-Instruct
python3 -u experiments/smooth_cutoff.py run --model Qwen/Qwen2.5-7B-Instruct --temp "$TEMP" --batch "${BATCH:-384}" --out "experiments/smooth_cutoff_7B_T${TEMP}.json" ${EXTRA:-}
date
