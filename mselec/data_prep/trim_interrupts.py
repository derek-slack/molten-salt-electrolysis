"""Cut each current interrupt out of a Graphtec GL260 log and write a small file.

Keeps, for every interrupt found by saltdb.electrochem.graphtec.detect_pulses:
  - PRE seconds before the interrupt t* (on-state: gives V_on and i_on)
  - everything after t* until the current comes back on, capped at POST seconds
All pulses are kept, whatever their status, so bad ones can be inspected too.

Run from the repository root:
  $PY trim_interrupts.py RUN-B.CSV RUN-A.CSV --pre 10 --post 120

Writes <name>_interrupts.csv.gz (columns: pulse, status, t_star, t_rel, V, I)
and prints one line per interrupt.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from saltdb.electrochem.graphtec import detect_pulses, load_graphtec


def _pick(obj, names, what):
    """Return the first attribute or column of obj found in names."""
    for n in names:
        if isinstance(obj, pd.DataFrame) and n in obj.columns:
            return obj[n].to_numpy()
        if hasattr(obj, n):
            return getattr(obj, n)
    shown = list(obj.columns) if isinstance(obj, pd.DataFrame) else [a for a in dir(obj) if not a.startswith("_")]
    sys.exit(f"Could not find {what} (tried {names}). Available: {shown}")


def trim(path, pre, post, on_threshold):
    rec = load_graphtec([path])
    t = np.asarray(_pick(rec, ("t", "time", "t_s"), "time"), float)
    V = np.asarray(_pick(rec, ("V", "voltage", "v"), "voltage"), float)
    I = np.asarray(_pick(rec, ("I", "current", "i"), "current"), float)

    pulses = detect_pulses(rec)
    if isinstance(pulses, tuple):
        pulses = pulses[0]

    dt = np.median(np.diff(t))
    print(f"\n{Path(path).name}: {len(t)} samples, median dt {dt * 1e3:.1f} ms, {len(pulses)} pulses")
    print(f"{'pulse':>5s} {'status':18s} {'t_star_s':>10s} {'off_s':>7s} {'V_on':>8s} {'I_on':>8s}")

    frames = []
    for k, p in enumerate(pulses, start=1):
        ts = float(_pick(p, ("t_star", "t_off", "t_interrupt"), "interrupt time t*"))
        status = str(getattr(p, "status", "unknown"))

        after = np.nonzero((t > ts + 2 * dt) & (np.abs(I) > on_threshold))[0]
        t_end = min(ts + post, t[after[0]] if after.size else t[-1])
        m = (t >= ts - pre) & (t <= t_end)

        on = (t >= ts - min(pre, 2.0)) & (t < ts)
        V_on = V[on].mean() if on.any() else np.nan
        I_on = I[on].mean() if on.any() else np.nan
        print(f"{k:5d} {status:18s} {ts:10.2f} {t_end - ts:7.1f} {V_on:8.4f} {I_on:8.3f}")

        frames.append(pd.DataFrame({
            "pulse": k, "status": status, "t_star": ts,
            "t_rel": t[m] - ts, "V": V[m], "I": I[m],
        }))

    if not frames:
        print("  no interrupts found; nothing written")
        return
    out = Path(path).with_name(Path(path).stem + "_interrupts.csv.gz")
    pd.concat(frames).to_csv(out, index=False, float_format="%.6g")
    print(f"  wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--pre", type=float, default=10.0, help="seconds kept before t* (default 10)")
    ap.add_argument("--post", type=float, default=120.0, help="max seconds kept after t* (default 120)")
    ap.add_argument("--on-threshold", type=float, default=0.5, help="current (A) counted as 'on' (default 0.5)")
    a = ap.parse_args()
    for f in a.files:
        trim(f, a.pre, a.post, a.on_threshold)


if __name__ == "__main__":
    main()
