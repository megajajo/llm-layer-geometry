#!/bin/bash
# Stage 2 smoke test for Gemma-7B. fp32 padding check on 64 WikiText-20 sequences (strict tolerance:
# separates a masking bug from bf16 rounding); then bf16, 1,024 sequences each: WikiText-20 (+ measures) and
# FineWeb-256 (pre-tokenized path); bf16 vs fp32 by site.
#   sbatch slurm/smoke_gemma.sh
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --job-name=smoke-gemma
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint='gpu_cc:8.6|gpu_cc:8.9|gpu_cc:9.0'   # >= 46 GB: fp32 weights are 34 GB
#SBATCH --output=logs/%x_%j.out
#SBATCH --signal=B:SIGINT@120   # trap fires 2 min before the time limit, results get synced

set -eo pipefail
source slurm/common.sh
MODEL=google/gemma-7b
WT=$SEQS/wikitext103_train_normal_n50000_len20_seed0.jsonl
FW=$SEQS/gemma-7b/fineweb10bt_normal_n50000_len256_seed0.jsonl
OUT=$SCRATCH/smoke_gemma
DEST=$RUNS/smoke_gemma_$SLURM_JOB_ID
trap 'sync_back $OUT $DEST; exit 2' SIGINT SIGTERM

run python scripts/extract.py --model $MODEL --dtype fp32 --sequences "$WT" --limit 64 --out "$OUT/wt_fp32"
run python scripts/extract.py --model $MODEL --dtype bf16 --padding-rtol 0.5 --sequences "$WT" --limit 1024 --out "$OUT/wt"
run python scripts/measure.py --run "$OUT/wt" --partitions 1 --partition-size 1024
run python scripts/extract.py --model $MODEL --dtype bf16 --padding-rtol 0.5 --sequences "$FW" --limit 1024 --batch-size 32 \
  --out "$OUT/fw256"
sync_back "$OUT" "$DEST"
python scripts/compare_dtype.py "$DEST/wt_fp32" "$DEST/wt"
for r in wt_fp32 wt fw256; do
  echo "== check $r"; python scripts/check_run.py "$DEST/$r"
done
