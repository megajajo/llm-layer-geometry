#!/bin/bash
# Stage 2 smoke test for Qwen3-8B-Base (~30 min): real weights in bf16, all 38 sites.
#   sbatch slurm/smoke_qwen.sh
# 1. WikiText-20, 1,024 sequences, <|endoftext|> prepended (--bos model: Qwen3's tokenizer has no BOS,
#    its config names <|endoftext|> as bos_token_id) -> spread + ID on one partition.
# 2. The same sequences with nothing prepended (--bos none) -> same measures, to compare before
#    fixing the BOS choice for the full runs.
# 3. FineWeb-256 (Qwen-tokenized ids), 1,024 sequences: tests the pre-tokenized path at full length.
# Tests: weights load from the offline cache, padding and final-norm checks on the real model,
# fp16 range of real activations, timing per sequence for sizing the full jobs.
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --time=01:30:00
#SBATCH --job-name=smoke-qwen
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint='gpu_cc:8.0|gpu_cc:8.6|gpu_cc:8.9|gpu_cc:9.0'
#SBATCH --output=logs/%x_%j.out
#SBATCH --signal=B:SIGINT@120   # trap fires 2 min before the time limit, results get synced

set -eo pipefail
source slurm/common.sh
MODEL=Qwen/Qwen3-8B-Base
WT=$SEQS/wikitext103_train_normal_n50000_len20_seed0.jsonl
FW=$SEQS/qwen3-8b-base/fineweb10bt_normal_n50000_len256_seed0.jsonl
OUT=$SCRATCH/smoke_qwen
DEST=$RUNS/smoke_qwen_$SLURM_JOB_ID
trap 'sync_back $OUT $DEST; exit 2' SIGINT SIGTERM

for BOS in model none; do
  run python scripts/extract.py --model $MODEL --dtype bf16 --bos $BOS --sequences "$WT" --limit 1024 \
    --out "$OUT/wt_bos-$BOS"
  run python scripts/measure.py --run "$OUT/wt_bos-$BOS" --partitions 1 --partition-size 1024
done
run python scripts/extract.py --model $MODEL --dtype bf16 --sequences "$FW" --limit 1024 --batch-size 32 \
  --out "$OUT/fw256"
sync_back "$OUT" "$DEST"
for r in wt_bos-model wt_bos-none fw256; do
  echo "== check $r"; python scripts/check_run.py "$DEST/$r"
done
