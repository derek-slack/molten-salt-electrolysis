"""The measured voltage during every hold and the rest after it, raw: to see instability by eye.

One figure per run (--run LABEL=FILE=AREA_m2, repeat for several runs): a grid of pulses, each panel the cell voltage
from the start of the hold to the end of the rest (time from the interrupt), raw samples in light grey and 1 s means
in blue, current on a second axis. Titles give the current density, the hold-voltage drift and the 1 s fluctuation sd
(detrended with a 20 s running median, current ripple not removed). An inset row repeats the last --zoom s of the
hold with the voltage minus its median, all panels on the same mV scale (--span), so the size of the fluctuations
compares directly between pulses and runs.

No JAX, seconds. Usage (from the repository root):
  $JPY saltdb/plotting/plot_hold_traces.py \
      --run "RUN-A=runs/RUN-A/RUN_A_full_interrupts.csv.gz=30e-4" \
      --run "RUN-B=runs/RUN-B/RUN_B_full_interrupts.csv.gz=50e-4" \
      --i-lim "RUN-A=0.12" --i-lim "RUN-B=0.25" --out runs/ELT_hold_traces
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
RAW, MEAN, CUR, WARN = "#c9c9c9", "#257de0", "#9c9c9c", "#b5450b"


def bin_mean(t, v, w):
    idx = np.floor((t - t[0]) / w).astype(int)
    n = np.bincount(idx)
    k = n > 0
    return np.bincount(idx, t)[k] / n[k], np.bincount(idx, v)[k] / n[k]


def hold_start(g):
    pre = g[g.t_rel < -0.05]
    I_on = float(g[(g.t_rel > -2) & (g.t_rel < -0.1)].I.abs().median())
    on = (pre.I.abs() > 0.5 * I_on).values
    k = len(on) - 1
    while k > 0 and on[k - 1]:
        k -= 1
    return float(pre.t_rel.values[k]), I_on, k > 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="'LABEL=FILE=AREA_m2' (repeat)")
    ap.add_argument("--i-lim", action="append", default=[], help="'LABEL=A/cm2' to flag pulses above it")
    ap.add_argument("--zoom", type=float, default=120.0, help="s at the end of the hold shown in the zoom row")
    ap.add_argument("--span", type=float, default=60.0, help="mV, full height of every zoom panel")
    ap.add_argument("--ncol", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    lims = {s.split("=")[0]: float(s.split("=")[1]) for s in a.i_lim}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False})
    for spec in a.run:
        label, path, area = spec.split("=")
        area = float(area)
        d = pd.read_csv(path)
        ks = sorted(d.pulse.unique())
        nc = min(a.ncol, len(ks))
        nr = int(np.ceil(len(ks) / nc))
        fig = plt.figure(figsize=(2.9 * nc, 4.6 * nr))
        gs = fig.add_gridspec(2 * nr, nc, height_ratios=[2.2, 1] * nr)
        rows = []
        for n, k in enumerate(ks):
            g = d[d.pulse == k].sort_values("t_rel")
            t0, I_on, complete = hold_start(g)
            i = I_on / area / 1e4
            post = g[g.t_rel > 0]
            back = post[post.I.abs() > 0.5]
            t1 = float(back.t_rel.min()) if len(back) else float(post.t_rel.max())
            w = g[(g.t_rel >= t0) & (g.t_rel <= t1)]
            h = g[(g.t_rel >= t0 + 20) & (g.t_rel <= -0.2)]
            tb, vb = bin_mean(h.t_rel.values, h.V.values, 1.0)
            trend = pd.Series(vb, index=pd.to_timedelta(tb - tb[0], unit="s")).rolling(
                "20s", center=True, min_periods=3).median().values
            sd = 1e3 * float(np.std(vb - trend))
            drift = 1e3 * 60 * float(np.polyfit(h.t_rel.values, h.V.values, 1)[0])
            above = label in lims and i > lims[label]
            rows.append(dict(run=label, pulse=k, i_A_cm2=i, hold_s=-t0, hold_complete=complete,
                             sd_1s_mV=sd, drift_mV_min=drift, V_end_hold=float(h.V.values[-50:].mean())))
            r, c = 2 * (n // nc), n % nc
            ax = fig.add_subplot(gs[r, c])
            ax.plot(w.t_rel, w.V, color=RAW, lw=0.4, rasterized=True)
            tw, vw = bin_mean(w.t_rel.values, w.V.values, 1.0)
            ax.plot(tw, vw, color=MEAN, lw=0.9)
            ax.axvline(0, color=INK2, lw=0.7, ls=":")
            ax2 = ax.twinx()
            ax2.plot(w.t_rel, w.I, color=CUR, lw=0.4, alpha=0.6, rasterized=True)
            ax2.set_ylim(0, 2.5 * max(I_on, 1e-3))
            ax2.tick_params(colors=CUR, labelsize=7)
            ax2.spines["top"].set_visible(False)
            ax.set_title(f"pulse {k}: {i:.3f} A/cm²{'  (above i_lim)' if above else ''}\n"
                         f"drift {drift:+.0f} mV/min, sd {sd:.1f} mV" + ("" if complete else "\n(hold starts before file)"),
                         loc="left", fontsize=8, color=WARN if above else INK)
            ax.grid(True, color=GRID, lw=0.4)
            if c == 0:
                ax.set_ylabel("V (V)")
            if c == nc - 1:
                ax2.set_ylabel("I (A)", color=CUR)
            z = h[h.t_rel >= -a.zoom]
            axz = fig.add_subplot(gs[r + 1, c])
            tz, vz = bin_mean(z.t_rel.values, z.V.values, 0.2)
            med = float(np.median(z.V))
            axz.plot(z.t_rel, 1e3 * (z.V - med), color=RAW, lw=0.4, rasterized=True)
            axz.plot(tz, 1e3 * (vz - med), color=WARN if above else MEAN, lw=0.8)
            axz.set_ylim(-a.span / 2, a.span / 2)
            axz.set_xlim(-a.zoom, 0)
            axz.grid(True, color=GRID, lw=0.4)
            axz.set_xlabel("time from interrupt (s)", fontsize=7)
            if c == 0:
                axz.set_ylabel(f"V − median (mV)\nlast {a.zoom:g} s of hold", fontsize=7)
        fig.suptitle(f"{label}: cell voltage through each hold and rest (grey raw 20 ms, blue 1 s means; current, right "
                     f"axis). Lower rows: last {a.zoom:g} s of each hold, same {a.span:g} mV scale, 0.2 s means",
                     x=0.01, ha="left", fontsize=10, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        out = f"{a.out}_{label.replace(' ', '_')}.png"
        fig.savefig(out, dpi=130)
        T = pd.DataFrame(rows)
        print(T.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        print(f"wrote {out}\n")


if __name__ == "__main__":
    main()
