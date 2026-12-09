"""Per-site relative error and cosine distance between a fp32 run and a bf16 run of the same sequences.

    python scripts/compare_dtype.py <fp32 run> <bf16 run>
"""

import json
import sys

import numpy as np

ref, low = sys.argv[1], sys.argv[2]
for s in json.load(open(f"{ref}/meta.json"))["sites"]:
    a = np.load(f"{ref}/states/{s}.npy").astype(np.float32)
    b = np.load(f"{low}/states/{s}.npy")[: len(a)].astype(np.float32)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    rel, cos = np.linalg.norm(a - b, axis=1) / na, 1 - (a * b).sum(1) / (na * nb)
    print(f"{s}: bf16 vs fp32 rel. error median {np.median(rel):.4f} max {rel.max():.4f}, mean cos distance {cos.mean():.1e}")
