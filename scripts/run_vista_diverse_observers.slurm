#!/bin/bash
#SBATCH -J observers
#SBATCH -o logs/observers_%j.out
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:05:00
#SBATCH -A TG-NAIRR260323
# sbatch -p gh-dev --export=ALL,KIND=examples scripts/run_vista_diverse_observers.slurm      (resumes from the last finished batch; PILOT=1 for the trial of both kinds)
set -euo pipefail
module load gcc cuda python3
source /work/11759/crodriguez3/vista/droplet/venv/bin/activate
export HF_HOME=/scratch/11759/crodriguez3/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
cd /work/11759/crodriguez3/vista/diverse_observers
date; cat COMMIT; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
go() { python3 -u experiments/diverse_observers.py run --model Qwen/Qwen2.5-7B-Instruct "$@"; }
if [ -n "${PILOT:-}" ]; then for k in examples methods; do go --kind $k --pilot --limit 100 --out experiments/pilot_$k.json; done
else go --kind "$KIND" --out "experiments/diverse_observers_7B_$KIND.json"; fi
date
