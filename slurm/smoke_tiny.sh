#!/bin/bash
# Stage 1 smoke test: tiny random model of the $MODEL architecture (default Llama-3) with its real tokenizer,
#   sbatch [--export=ALL,MODEL=Qwen/Qwen3-8B-Base] slurm/smoke_tiny.sh
# Python startup from $DATA alone took ~7 min on the first attempt, too close to devel's 10-min cap, hence short.
# Tests: env activation, GPU visible, offline HF cache, write to $SCRATCH, sync to $DATA, checker.
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --job-name=smoke-tiny
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint='gpu_cc:7.5|gpu_cc:8.0|gpu_cc:8.6|gpu_cc:8.9|gpu_cc:9.0'   # our torch build has no kernels for V100/P100
#SBATCH --output=logs/%x_%j.out
#SBATCH --signal=B:SIGINT@120   # trap fires 2 min before the time limit, results get synced

set -eo pipefail
source slurm/common.sh
OUT=$SCRATCH/smoke_tiny
DEST=$RUNS/smoke_tiny_$SLURM_JOB_ID
trap 'sync_back $OUT $DEST; exit 2' SIGINT SIGTERM

run python scripts/extract.py --model "${MODEL:-meta-llama/Meta-Llama-3-8B}" --tiny --sequences "$SEQS/wikitext103_train_normal_n50000_len20_seed0.jsonl" \
  --limit 512 --out "$OUT"
run python scripts/measure.py --run "$OUT" --partitions 1 --partition-size 512
sync_back "$OUT" "$DEST"
python scripts/check_run.py "$DEST"
