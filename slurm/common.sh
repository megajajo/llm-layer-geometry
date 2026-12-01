# Sourced by every job script, submitted from the repository root. Data lives under THESIS_ROOT:
#   $THESIS_ROOT/envs/thesis conda env (+ thesis.tar, its pack: slurm/pack_env.sh)
#   $THESIS_ROOT/hf          Hugging Face cache (model weights, datasets)
#   $THESIS_ROOT/sequences   input sequences (make_sequences.py)
#   $THESIS_ROOT/runs        one directory per run, synced back from $SCRATCH

export THESIS_ROOT=${THESIS_ROOT:-$DATA/thesis}
export HF_HOME=$THESIS_ROOT/hf
export HF_HUB_OFFLINE=1          # compute nodes: never download, fail fast if something is missing
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
SEQS=$THESIS_ROOT/sequences
RUNS=$THESIS_ROOT/runs

ENV=$THESIS_ROOT/envs/thesis
PACK=$ENV.tar

# Drop conda/Python state inherited from the submitting shell; otherwise `source activate` skips activation.
for v in $(compgen -e | grep -E '^(CONDA_(PREFIX(_[0-9]+)?|DEFAULT_ENV|SHLVL|PROMPT_MODIFIER)|PYTHONHOME|PYTHONPATH)$'); do
  unset "$v"
done

module purge
module load Anaconda3/2025.06-1
# Run from a copy of the env on node-local disk: imports from $DATA are very slow.
# $TMPDIR may be a /tmp shared by every job on the node: one directory per job, removed on exit.
LOCAL_ENV=
if [ -f "$PACK" ] && [ -n "$TMPDIR" ]; then
  if [ -n "$(find "$ENV"/lib/python3*/site-packages -mindepth 1 -maxdepth 1 -not -name __pycache__ -newer "$PACK" -print -quit)" ]; then
    echo "env changed since it was packed: run slurm/pack_env.sh first"; exit 1
  fi
  need_kb=$(( $(stat -c %s "$PACK") / 1024 * 12 / 10 ))
  free_kb=$(df -Pk "$TMPDIR" | awk 'NR == 2 {print $4}')
  if [ "$free_kb" -gt "$need_kb" ]; then
    LOCAL_ENV=$(mktemp -d "$TMPDIR/thesis_env.XXXXXX")
    trap 'rm -rf "$LOCAL_ENV"' EXIT
  else
    echo "only $((free_kb / 1048576)) GB free in $TMPDIR, pack needs $((need_kb / 1048576)) GB"
  fi
fi
if [ -n "$LOCAL_ENV" ] && t=$SECONDS && tar -xf "$PACK" -C "$LOCAL_ENV"; then
  source "$LOCAL_ENV/bin/activate"
  conda-unpack
  echo "env unpacked to $LOCAL_ENV in $((SECONDS - t))s"
else
  [ -n "$LOCAL_ENV" ] && rm -rf "$LOCAL_ENV" && LOCAL_ENV=
  echo "no local env copy: using $ENV directly, imports will be slow"
  source activate "$ENV"
fi
export PYTHONPATH=$PWD/src   # layergeom is not in the pack

# Fail fast unless `python` is the env's own interpreter (not the module's base Python).
PY_PREFIX=$(realpath "$(python -c 'import sys; print(sys.prefix)')")
if [ "$PY_PREFIX" != "$(realpath "$ENV")" ] && [ "$PY_PREFIX" != "$(realpath "${LOCAL_ENV:-/nonexistent}" 2>/dev/null)" ]; then
  echo "wrong python: $(command -v python) (prefix $PY_PREFIX), expected the env at $ENV"; exit 1
fi
echo "python: $PY_PREFIX"

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "code commit $(git rev-parse --short HEAD 2>/dev/null) $(git status --porcelain 2>/dev/null | grep -q . && echo '(dirty)')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU"

# sync_back <scratch_dir> <dest_dir>
sync_back() { mkdir -p "$2" && rsync -a "$1"/ "$2"/ && echo "synced to $2"; }
# run <cmd...>: background + wait, because bash defers traps until a foreground command exits
run() { "$@" & wait $!; }
