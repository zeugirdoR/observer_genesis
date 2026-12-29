#!/bin/bash
# ==============================================================================
# TACC Vista (GH200 96 GB) Scaling Script — Phase 8 (Referee-Audited)
# ==============================================================================
# Fixed per REFEREE_REPORT_PHASE8.md §2:
#   - Uses committed `logs/.gitkeep` so Slurm `-o logs/...` never fails at start.
#   - Fails fast on `module load` (no `|| true`).
#   - Activates Vista's real Python venv: `$WORK/droplet/venv/bin/activate`.
#   - Runs ONE benchmark per Slurm job with per-item JSONL checkpointing & `--resume`
#     so a wall-clock timeout loses at most 1 item.
#   - Drops impossible 72B bf16 on 1x 96 GB GH200; cleanly supports 1.5B, 7B, 14B, 32B.
#   - Uses a fresh unseen test seed (`SEED=2026`) for Stages 2-3 (Stage 1 uses `42`).
#   - Pass allocation at submission time: `sbatch -A <YOUR_ALLOCATION> ...`
#
# Pre-Registered 4-Stage Vista Workflow (see PHASE8_PREREGISTRATION.md):
#
#   0. Clone / pull repo on $WORK and ensure `logs/` exists:
#        cd $WORK && git clone https://github.com/zeugirdoR/observer_genesis.git
#        cd observer_genesis && mkdir -p logs experiments
#
#   1. Download weights & GSM8K on a LOGIN node (compute nodes have no internet;
#      $SCRATCH files unused >10 days may be purged, so download shortly before runs):
#        module load gcc cuda python3
#        source "$WORK/droplet/venv/bin/activate"
#        export HF_HOME="$SCRATCH/hf_cache"
#        python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct')"
#        python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct')"
#        python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-32B-Instruct')"
#        python3 -c "from datasets import load_dataset; load_dataset('openai/gsm8k', 'main', split='test')"
#
#   2. Stage 1 — Reproduction & timing check on `gh-dev` (1.5B, seed 42):
#        MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct BENCHMARK=2 SEED=42 KNAVES_PER_N=12 \
#          sbatch -A <ALLOC> -p gh-dev -t 01:00:00 scripts/run_vista_h200_qwen_toi.slurm
#
#   3. Stage 2 — 7B on fresh test seed (`SEED=2026`), ONE job per benchmark:
#        MODEL_ID=Qwen/Qwen2.5-7B-Instruct BENCHMARK=2 SEED=2026 KNAVES_PER_N=100 \
#          sbatch -A <ALLOC> -p gh -t 04:00:00 scripts/run_vista_h200_qwen_toi.slurm
#        MODEL_ID=Qwen/Qwen2.5-7B-Instruct BENCHMARK=4 SEED=2026 BABILONG_PER_LEN=50 \
#          sbatch -A <ALLOC> -p gh -t 04:00:00 scripts/run_vista_h200_qwen_toi.slurm
#        MODEL_ID=Qwen/Qwen2.5-7B-Instruct BENCHMARK=3 SEED=2026 N_GSM8K=1319 \
#          sbatch -A <ALLOC> -p gh -t 04:00:00 scripts/run_vista_h200_qwen_toi.slurm
#
#   4. Stage 3 — 32B (~65 GB bf16, fits 1x 96 GB GH200) ONLY on benchmarks passing Stage 2:
#        MODEL_ID=Qwen/Qwen2.5-32B-Instruct BATCH_SIZE=16 BENCHMARK=2 SEED=2026 KNAVES_PER_N=100 \
#          sbatch -A <ALLOC> -p gh -t 08:00:00 scripts/run_vista_h200_qwen_toi.slurm
# ==============================================================================

#SBATCH -J qwen_toi_p8
#SBATCH -o logs/qwen_toi_p8_%j.out
#SBATCH -e logs/qwen_toi_p8_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00

set -euo pipefail

mkdir -p logs experiments

module purge || true
module load gcc cuda python3

VENV_PATH="${VENV_PATH:-${WORK}/droplet/venv/bin/activate}"
if [[ ! -f "${VENV_PATH}" ]]; then
    echo "ERROR: Vista Python venv not found at ${VENV_PATH}" >&2
    exit 1
fi
source "${VENV_PATH}"
python3 -c "import torch, transformers, accelerate, scipy; assert torch.cuda.is_available(); print('ENV OK:', torch.__version__, transformers.__version__)"

# Offline HF cache on fast $SCRATCH
export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME}/hf_cache}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# --- Single-Benchmark Job Configuration ---
# Single 96 GB GH200 fits cleanly in bf16:
#   - Qwen/Qwen2.5-1.5B-Instruct (~3 GB VRAM,  BATCH_SIZE=32)  [Stage 1 reproduction]
#   - Qwen/Qwen2.5-7B-Instruct   (~15 GB VRAM, BATCH_SIZE=32)  [Stage 2 main sweep]
#   - Qwen/Qwen2.5-14B-Instruct  (~29 GB VRAM, BATCH_SIZE=24)  [Optional mid-scale]
#   - Qwen/Qwen2.5-32B-Instruct  (~65 GB VRAM, BATCH_SIZE=16)  [Stage 3 flagship]
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
BENCHMARK="${BENCHMARK:-2}"               # 1=1A, 5=1B, 2=Knaves, 3=GSM8K, 4=BABILong
BATCH_SIZE="${BATCH_SIZE:-96}"            # 96-128 for 7B, 32 for 32B on 96 GB GH200!
PUZZLE_CHUNK="${PUZZLE_CHUNK:-16}"        # Batch 16 Knaves puzzles together (6x-10x faster on GH200!)
SEED="${SEED:-2026}"                      # Fresh unseen seed (use 42 ONLY for Stage 1 reproduction!)
N_GSM8K="${N_GSM8K:-1319}"                # Full 1,319 official GSM8K test set (96% power for +2 pts!)
KNAVES_PER_N="${KNAVES_PER_N:-100}"       # 400 total puzzles (100/level, >99% power for +10 pts!)
BABILONG_PER_LEN="${BABILONG_PER_LEN:-50}"
BABILONG_LENGTHS="${BABILONG_LENGTHS:-1024,2048,4096,8192,16384}"
K_OBSERVERS="${K_OBSERVERS:-8}"
K_BIG_KNAVES="${K_BIG_KNAVES:-32}"        # Matches/exceeds TOI tokens even with re-evolution!
K_BIG_GSM8K="${K_BIG_GSM8K:-16}"

SAFE_TAG="$(echo "${MODEL_ID}" | tr '/' '_' | tr -cd 'A-Za-z0-9._-')"
OUT_JSON="experiments/phase8_vista_${SAFE_TAG}_seed${SEED}_b${BENCHMARK}.json"

echo "========================================================================"
echo "TACC VISTA GH200 (96 GB) — PHASE 8 QWEN2.5 + TOI (REFEREE-AUDITED)"
echo "  Job ID:    ${SLURM_JOB_ID:-local}"
echo "  Node:      $(hostname)"
echo "  Model:     ${MODEL_ID}"
echo "  Benchmark: ${BENCHMARK} | Seed: ${SEED} | Batch: ${BATCH_SIZE}"
echo "  Output:    ${OUT_JSON} (with per-item JSONL + --resume)"
echo "========================================================================"
nvidia-smi || true

python3 -u experiments/run_phase8_qwen_toi.py \
    --model "${MODEL_ID}" \
    --dtype bfloat16 \
    --batch-size "${BATCH_SIZE}" \
    --puzzle-chunk "${PUZZLE_CHUNK}" \
    --benchmarks "${BENCHMARK}" \
    --seed "${SEED}" \
    --k-observers "${K_OBSERVERS}" \
    --k-big-knaves "${K_BIG_KNAVES}" \
    --k-big-gsm8k "${K_BIG_GSM8K}" \
    --window-tokens 512 \
    --n-gsm8k "${N_GSM8K}" \
    --knaves-per-n "${KNAVES_PER_N}" \
    --babilong-per-len "${BABILONG_PER_LEN}" \
    --babilong-lengths "${BABILONG_LENGTHS}" \
    --resume \
    --merge \
    --output "${OUT_JSON}"

echo "Done! Summary -> ${OUT_JSON}"
