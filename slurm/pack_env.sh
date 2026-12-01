#!/bin/bash
# Pack the conda env into one tar that jobs unpack onto node-local disk (common.sh): imports from $DATA are slow.
# Re-run on an interactive node after every change to the env; jobs refuse to start on a stale pack.
set -eo pipefail
export THESIS_ROOT=${THESIS_ROOT:-$DATA/thesis}
ENV=$THESIS_ROOT/envs/thesis

module purge
module load Anaconda3/2025.06-1
source activate "$ENV"
pip install conda-pack
# layergeom is installed editable, so it is left out; jobs import it from the repo (PYTHONPATH)
conda-pack -p "$ENV" --format tar -o "$ENV.partial.tar" --ignore-editable-packages --ignore-missing-files --force
mv "$ENV.partial.tar" "$ENV.tar"     # only a finished pack ever has the name jobs look for
ls -lh "$ENV.tar"
