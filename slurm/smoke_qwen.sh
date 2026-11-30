#!/bin/bash
# Stage 2 smoke test for Qwen3-8B-Base. fp32 padding check on 64 WikiText-20 sequences (strict tolerance:
# separates a masking bug from bf16 rounding); then bf16, 1,024 sequences each: WikiText-20 with --bos model
# and --bos none (+ measures, to choose the BOS), and FineWeb-256 (pre-tokenized path); bf16 vs fp32 by site.
#   sbatch slurm/smoke_qwen.sh
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --time=01:30:00
#SBATCH --job-name=smoke-qwen
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint='gpu_cc:8.6|gpu_cc:8.9|gpu_cc:9.0'   # >= 46 GB: fp32 weights are 33 GB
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

run python scripts/extract.py --model $MODEL --dtype fp32 --sequences "$WT" --limit 64 --out "$OUT/wt_fp32"
for BOS in model none; do
  run python scripts/extract.py --model $MODEL --dtype bf16 --padding-rtol 0.5 --bos $BOS --sequences "$WT" --limit 1024 \
    --out "$OUT/wt_bos-$BOS"
  run python scripts/measure.py --run "$OUT/wt_bos-$BOS" --partitions 1 --partition-size 1024
done
run python scripts/extract.py --model $MODEL --dtype bf16 --padding-rtol 0.5 --sequences "$FW" --limit 1024 --batch-size 32 \
  --out "$OUT/fw256"
sync_back "$OUT" "$DEST"
python - "$DEST" <<'EOF'
import json, sys
import numpy as np
d = sys.argv[1]
for s in json.load(open(f"{d}/wt_fp32/meta.json"))["sites"]:
    a = np.load(f"{d}/wt_fp32/states/{s}.npy").astype(np.float32)
    b = np.load(f"{d}/wt_bos-model/states/{s}.npy")[: len(a)].astype(np.float32)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    rel, cos = np.linalg.norm(a - b, axis=1) / na, 1 - (a * b).sum(1) / (na * nb)
    print(f"{s}: bf16 vs fp32 rel. error median {np.median(rel):.4f} max {rel.max():.4f}, mean cos distance {cos.mean():.1e}")
EOF
for r in wt_fp32 wt_bos-model wt_bos-none fw256; do
  echo "== check $r"; python scripts/check_run.py "$DEST/$r"
done
