"""Small helpers shared by the fitting, plotting and diagnostic scripts."""

import numpy as np


def parse_pulses(spec):
    """Pulse list from a spec such as "1-4,7,9-10". Empty parts are skipped."""
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def bin_mean(t, V, width):
    """Means of t and V in consecutive bins of width s (no binning if width <= 0)."""
    if width <= 0:
        return t, V
    idx = np.floor((t - t[0]) / width).astype(int)
    n = np.bincount(idx)
    keep = n > 0
    return (np.bincount(idx, t)[keep] / n[keep], np.bincount(idx, V)[keep] / n[keep])


def load_gamma(path, T_C, draw):
    """(x, Gamma) at one temperature and parameter draw from an activity table .npz."""
    Z = np.load(path, allow_pickle=True)
    Ts = np.atleast_1d(np.asarray(Z["T_C"], float))
    k = int(np.argmin(np.abs(Ts - T_C)))
    if abs(Ts[k] - T_C) > 1e-6:
        raise SystemExit(f"table has no temperature {T_C} C (has {list(Ts)})")
    g = np.asarray(Z["gamma"], float)
    g = g[draw, k] if g.ndim == 3 else (g[k] if g.ndim == 2 else g)
    return np.asarray(Z["x"], float), g
