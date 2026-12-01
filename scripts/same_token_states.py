"""States of the same-token sample (competitor/same_token.npz) at every block except the last.

Writes `<run>/states/same_token_layers_00_<L-1>.npz` (float16, `context` plus one array per
block) and a `.meta.json` sidecar. The last block and `final_norm` are read from the full
state files, as in notebook 06.

    python scripts/same_token_states.py --run $DATA/thesis/runs/qwen3-8b_fw256_normal
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from layergeom import runinfo

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
args = p.parse_args()

run_meta = runinfo.load_run(args.run)
competitor_meta = runinfo.load_run(args.run / "competitor")
blocks = [s for s in run_meta["sites"] if s.startswith("layer_")][:-1]
with np.load(args.run / "competitor" / "same_token.npz") as sample:
    context = sample["context"]

out = args.run / "states" / f"same_token_layers_{blocks[0][-2:]}_{blocks[-1][-2:]}.npz"
sidecar = out.with_suffix(".meta.json")
if out.exists() and sidecar.exists() and json.loads(sidecar.read_text()).get("status") == "complete":
    raise SystemExit(f"already complete: {out}")
meta = runinfo.base_meta(args)
meta.update(extraction_git=run_meta["git"], competitor_git=competitor_meta["git"],
            blocks=blocks, n_contexts=len(context))
runinfo.write_json(out.with_suffix(".meta.json"), meta)
t0 = time.time()

order = np.argsort(context)
inverse = np.argsort(order)
arrays = {"context": context}
for site in blocks:
    with open(args.run / "states" / f"{site}.npy", "rb") as f:
        read_header = {(1, 0): np.lib.format.read_array_header_1_0,
                       (2, 0): np.lib.format.read_array_header_2_0}[np.lib.format.read_magic(f)]
        shape, fortran, dtype = read_header(f)
        assert not fortran and len(shape) == 2
        offset, row = f.tell(), shape[1] * dtype.itemsize
        rows = []
        for i in context[order]:
            f.seek(offset + int(i) * row)
            rows.append(np.frombuffer(f.read(row), dtype=dtype))
    arrays[site] = np.stack(rows)[inverse].astype(np.float16)
    print(site, arrays[site].shape, flush=True)
tmp = out.with_name(out.stem + ".partial.npz")
np.savez(tmp, **arrays)
tmp.replace(out)

meta.update(status="complete", seconds=round(time.time() - t0, 1))
runinfo.write_json(out.with_suffix(".meta.json"), meta)
print(f"wrote {out} in {meta['seconds']}s")
