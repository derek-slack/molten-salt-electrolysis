"""Crop an activity table (jax_activity_table.py output) to the contiguous x range around --x-b where Gamma > 0 at every
temperature and draw. A wide table (x 0.05-0.90) has flagged points near liquid miscibility gaps at its ends, where
ln a decreases with x; Phi(x) is not invertible there and the transient model fails. Every array whose last axis is
the x grid is sliced; everything else (edges, theta, metadata) is copied unchanged.

Usage:  python saltdb/electrochem/crop_activity_table.py logs/act_table.npz --x-b 0.44 \
            --out logs/act_table.npz
"""

from __future__ import annotations

import argparse

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table")
    ap.add_argument("--x-b", type=float, required=True, help="bulk composition (must lie inside the kept range)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    Z = np.load(a.table, allow_pickle=True)
    x = np.asarray(Z["x"], float)
    g = np.asarray(Z["gamma"], float).reshape(-1, len(x))
    ok = np.all(np.isfinite(g) & (g > 0), axis=0)
    kb = int(np.argmin(np.abs(x - a.x_b)))
    if not ok[kb]:
        raise SystemExit(f"Gamma <= 0 at x_b {a.x_b}: nothing to keep")
    lo = kb
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    hi = kb
    while hi < len(x) - 1 and ok[hi + 1]:
        hi += 1
    out = {}
    for k in Z.files:
        v = Z[k]
        out[k] = v[..., lo:hi + 1] if v.ndim >= 1 and v.shape[-1] == len(x) and k not in ("T_C",) else v
    np.savez(a.out, **out)
    print(f"{a.table}: x {x[0]:.4f}-{x[-1]:.4f} ({len(x)} points), {np.sum(~ok)} with Gamma <= 0 -> kept "
          f"x {x[lo]:.4f}-{x[hi]:.4f} ({hi - lo + 1} points); wrote {a.out}")


if __name__ == "__main__":
    main()
