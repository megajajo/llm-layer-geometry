#!/bin/bash
# E1 + E2 run matrix on Qwen3-8B-Base, mirroring the 16 Llama-3-8B runs (submit_e1.sh, submit_e2.sh):
#   WikiText-20 normal/shuffled; random init seeds 0-2 on both; FineWeb short/256 normal/shuffled;
#   random init seed 0 on FineWeb short and seeds 0-2 on FineWeb-256.
# Every run: extract -> measure array (38 sites) + bootstrap; FineWeb runs also -> competitor.
# Run on a login node from the repository root, after smoke_qwen.sh has passed:
#   FW_SHORT=<N> [BOS=model|none] bash slurm/submit_qwen3.sh
# FW_SHORT = the --short-tokens value used for the Qwen FineWeb sequences (see the run guide).
# BOS = what extract.py prepends (default model: <|endoftext|>; none: nothing). Fix it from the smoke test.
# extract.sh refuses to overwrite a complete run; its dependants then never start (scancel them).
set -eo pipefail
: "${FW_SHORT:?set FW_SHORT to the --short-tokens value used for the Qwen FineWeb sequences}"
BOS=${BOS:-model}
MODEL=Qwen/Qwen3-8B-Base
P=qwen3-8b                       # run-name prefix, as llama3-8b for Llama
ARRAY=0-37                       # 38 sites: layer_00..layer_36, final_norm
mkdir -p logs

WT_N=wikitext103_train_normal_n50000_len20_seed0.jsonl           # text: shared with Llama
WT_S=wikitext103_train_shuffled_n50000_len20_seed0.jsonl
FW=qwen3-8b-base                                                 # Qwen-tokenized FineWeb windows
FW_N=$FW/fineweb10bt_normal_n50000_len256_seed0.jsonl
FW_S=$FW/fineweb10bt_shuffled_n50000_len256_seed0.jsonl
FWS_N=$FW/fineweb10bt_normal_n50000_len${FW_SHORT}_seed0.jsonl
FWS_S=$FW/fineweb10bt_shuffled_n50000_len${FW_SHORT}_seed0.jsonl
for f in "$WT_N" "$WT_S" "$FW_N" "$FW_S" "$FWS_N" "$FWS_S"; do
  [ -f "${THESIS_ROOT:-$DATA/thesis}/sequences/$f" ] || { echo "missing sequences: $f"; exit 1; }
done
LONG=(--time=03:00:00)   # sbatch options for 256-token runs

jobid() { cut -d';' -f1; }   # --parsable prints "<id>;<cluster>"

# submit [sbatch options --] <name> <sequences file> <competitor: yes|no> [extract.py args]
submit() {
  local opts=()
  if [ "$1" != "${1#--}" ]; then while [ "$1" != "--" ]; do opts+=("$1"); shift; done; shift; fi
  local name=$1 seqs=$2 comp=$3; shift 3
  local ex me bo co=""
  ex=$(sbatch --parsable --export=ALL,MODEL=$MODEL "${opts[@]}" slurm/extract.sh "$name" "$seqs" --bos "$BOS" "$@" | jobid)
  me=$(sbatch --parsable --dependency=afterok:$ex --array=$ARRAY slurm/measure.sh "$name" | jobid)
  bo=$(sbatch --parsable --dependency=afterok:$ex slurm/bootstrap.sh "$name" | jobid)
  if [ "$comp" = yes ]; then co=", competitor $(sbatch --parsable --dependency=afterok:$ex slurm/competitor.sh "$name" | jobid)"; fi
  echo "$name: extract $ex, measure $me, bootstrap $bo$co"
}

# WikiText-20: pretrained and untrained (seeds 0-2), normal and shuffled
submit "${P}_normal"   "$WT_N" no
submit "${P}_shuffled" "$WT_S" no
for seed in 0 1 2; do
  submit "${P}-rand${seed}_normal"   "$WT_N" no --init random --seed "$seed"
  submit "${P}-rand${seed}_shuffled" "$WT_S" no --init random --seed "$seed"
done

# FineWeb, same documents at two lengths
submit "${P}_fw-short_normal"   "$FWS_N" yes
submit "${P}_fw-short_shuffled" "$FWS_S" yes
submit "${LONG[@]}" -- "${P}_fw256_normal"   "$FW_N" yes --batch-size 32
submit "${LONG[@]}" -- "${P}_fw256_shuffled" "$FW_S" yes --batch-size 32
submit "${P}-rand0_fw-short_normal" "$FWS_N" yes --init random --seed 0
for seed in 0 1 2; do
  submit "${LONG[@]}" -- "${P}-rand${seed}_fw256_normal" "$FW_N" yes --init random --seed "$seed" --batch-size 32
done
