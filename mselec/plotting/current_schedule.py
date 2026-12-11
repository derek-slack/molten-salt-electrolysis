"""Every current segment in a raw Graphtec log: to check that no pulse or current step was missed.

The interrupt detector only sees holds that end in an interrupt. This lists every stretch of (nearly) constant
current in the whole record, including steps from one current to another without an interrupt, short or aborted
holds, and anything before the first or after the last interrupt. A new segment starts wherever the 5 s median
current changes by more than --rel (relative) and --abs (A). Also plots I(t) and V(t) for the whole run.

No JAX, seconds. Usage (from the repository root):
  PYTHONPATH=$PWD $JPY saltdb/data_prep/current_schedule.py "runs/RUN-B/<raw>.CSV" --area 50e-4 \
      --out runs/RUN-B/RUN_B_schedule
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from saltdb.electrochem.graphtec import load_graphtec


def pick(obj, names):
    for n in names:
        if isinstance(obj, pd.DataFrame) and n in obj.columns:
            return obj[n].to_numpy()
        if hasattr(obj, n):
            return getattr(obj, n)
    raise SystemExit(f"none of {names} found")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--area", type=float, required=True, help="m2, for the A/cm2 column")
    ap.add_argument("--rel", type=float, default=0.05, help="relative change that starts a new segment")
    ap.add_argument("--abs", type=float, default=0.3, help="absolute change (A) that starts a new segment")
    ap.add_argument("--min-dur", type=float, default=5.0, help="segments shorter than this (s) are merged")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    rec = load_graphtec([a.file])
    t = np.asarray(pick(rec, ("t", "time", "t_s")), float)
    V = np.asarray(pick(rec, ("V", "voltage", "v")), float)
    I = np.asarray(pick(rec, ("I", "current", "i")), float)
    dt = float(np.median(np.diff(t)))
    w = max(1, int(round(5.0 / dt)))
    Im = pd.Series(I).rolling(w, center=True, min_periods=1).median().to_numpy()

    segs, s0 = [], 0
    for k in range(1, len(t)):
        ref = np.median(Im[s0:k]) if k - s0 < 5000 else np.median(Im[k - 5000:k])
        if abs(Im[k] - ref) > max(a.abs, a.rel * abs(ref)):
            segs.append((s0, k))
            s0 = k
    segs.append((s0, len(t)))
    rows = []
    for s, e in segs:
        dur = t[e - 1] - t[s]
        if rows and dur < a.min_dur:
            rows[-1]["end_s"] = t[e - 1]
            continue
        Iseg = float(np.median(I[s:e]))
        rows.append(dict(start_s=t[s], end_s=t[e - 1], I_A=Iseg, V_mean=float(np.mean(V[s:e]))))
    S = pd.DataFrame(rows)
    S["dur_s"] = S.end_s - S.start_s
    S["i_A_cm2"] = S.I_A.abs() / a.area / 1e4
    S["state"] = np.where(S.I_A.abs() > a.abs, "ON", "off")
    prev = S.state.shift()
    S["note"] = ""
    S.loc[(S.state == "ON") & (prev == "ON"), "note"] = "step without interrupt"
    n_on = int((S.state == "ON").sum())
    pd.set_option("display.width", 200)
    print(f"{a.file}: {len(t)} samples, dt {1e3 * dt:.1f} ms, {t[-1] - t[0]:.0f} s; {n_on} ON segments")
    print(S[["start_s", "end_s", "dur_s", "state", "I_A", "i_A_cm2", "V_mean", "note"]].to_string(
        index=False, float_format=lambda v: f"{v:.4g}"))
    S.to_csv(a.out + ".csv", index=False, float_format="%.6g")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    step = max(1, len(t) // 200000)
    fig, ax = plt.subplots(2, 1, figsize=(15, 6), sharex=True)
    ax[0].plot(t[::step] / 3600, I[::step], lw=0.4, color="#6b6b6b")
    for _, r in S[S.state == "ON"].iterrows():
        ax[0].text(r.start_s / 3600, r.I_A, f"{r.i_A_cm2:.3f}", fontsize=7, color="#257de0", va="bottom")
    ax[0].set_ylabel("I (A); labels A/cm²")
    ax[1].plot(t[::step] / 3600, V[::step], lw=0.4, color="#257de0")
    ax[1].set_ylabel("V (V)")
    ax[1].set_xlabel("time (h)")
    for axx in ax:
        axx.grid(True, color="#e6e6e6", lw=0.5)
    fig.suptitle(f"{a.file.split('/')[-1]}: whole record ({n_on} current-on segments, area {1e4 * a.area:g} cm²)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=130)
    print(f"wrote {a.out}.png, {a.out}.csv")


if __name__ == "__main__":
    main()
