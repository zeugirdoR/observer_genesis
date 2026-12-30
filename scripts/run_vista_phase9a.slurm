#!/bin/bash
#SBATCH -J og_phase9a
#SBATCH -o logs/phase9a_%j.out
#SBATCH -e logs/phase9a_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -A TG-NAIRR260323

set -euo pipefail

module load gcc cuda python3
source /work/11759/crodriguez3/vista/droplet/venv/bin/activate

export HF_HOME="/scratch/11759/crodriguez3/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

cd /work/11759/crodriguez3/vista/observer_genesis
mkdir -p logs experiments

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
SEED="${SEED:-2026}"
BATCH="${BATCH:-128}"
EXPS="${EXPS:-a1,a2_gsm8k,a2_knaves}"
A1_N="${A1_N:-200}"
A1_K="${A1_K:-8}"
A1_TEMPS="${A1_TEMPS:-1.0,1.4,1.8}"
A2_DEV="${A2_DEV:-80}"
A2_TEST="${A2_TEST:-160}"
A2_K="${A2_K:-32}"
PCHUNK="${PCHUNK:-4}"
SAFE_MODEL="${MODEL//\//_}"
OUT="${OUT:-experiments/phase9a_vista_${SAFE_MODEL}_seed${SEED}.json}"

echo "=== Phase 9A Vista GH200 Launch ==="
echo "JobID=${SLURM_JOB_ID} Host=$(hostname) Model=${MODEL} Seed=${SEED} Batch=${BATCH} Exps=${EXPS}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

python3 -u experiments/run_phase9a_toi_decoding.py \
  --model "${MODEL}" \
  --dtype bfloat16 \
  --batch-size "${BATCH}" \
  --experiments "${EXPS}" \
  --a1-n "${A1_N}" \
  --a1-k "${A1_K}" \
  --a1-temps "${A1_TEMPS}" \
  --a2-dev "${A2_DEV}" \
  --a2-test "${A2_TEST}" \
  --a2-k "${A2_K}" \
  --problem-chunk "${PCHUNK}" \
  --seed "${SEED}" \
  --out "${OUT}" \
  --resume
