#!/bin/bash
# Measures for one extracted run, CPU only, one array task per site (Llama-3-8B: 0-33, Qwen3-8B: 0-37, Gemma-7B: 0-29).
#   sbatch --array=0-33 slurm/measure.sh <run name> [measure.py args]
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --job-name=measure
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%A_%a.out

set -eo pipefail
NAME=$1; shift
source slurm/common.sh
RUN=$RUNS/$NAME
SITE=$(python -c "import json,sys; print(json.load(open('$RUN/meta.json'))['sites'][int(sys.argv[1])])" "$SLURM_ARRAY_TASK_ID")
echo "site $SITE"
python scripts/measure.py --run "$RUN" --sites "$SITE" --out "metrics_$SITE.jsonl" "$@"
