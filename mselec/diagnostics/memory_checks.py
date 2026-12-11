"""Does the cell remember earlier pulses? Three model-free checks on data already collected.

1. Rest voltages against cumulative charge. For every rest: V at fixed times after the interrupt (1 s, 10 s,
   --t-fixed s) and at the end of the rest (mean of the last 5 s before the current returns), against the charge
   passed so far per cm2. A boundary layer that resets each rest gives the same values for repeated currents; a slow
   reservoir (stratification of the crucible, Li loaded into the Al) makes them climb with charge.
2. Shape of the tail. -dV/dln t on log-log axes, from log-spaced bins of the raw rest. Semi-infinite diffusion
   (a reservoir with no convective cut-off: Li in the Al, stagnant melt) falls as t^-1/2 for t >> t_hold; a finite
   convective layer cuts off exponentially once t > delta^2/D (about 50-200 s for the convective estimate);
   a drifting baseline (stratification) shows as a flat or rising -dV/dln t. Pulse 1 is the clean case: no history.
3. Repeated-current pairs. From fit CSVs (--fit): K_c, K_a, delta_c, delta_a and V0 for pulses at the same current
   density, later pulse over earlier. Plain boundary layer: ratios 1. Memory: later pulse transports worse.

No JAX, seconds. Usage (from the repository root):
  $JPY saltdb/diagnostics/memory_checks.py \
      --run "RUN-A=runs/RUN-A/RUN_A_full_interrupts.csv.gz=30e-4" \
      --run "RUN-B=runs/RUN-B/RUN_B_full_interrupts.csv.gz=50e-4" \
      --i-lim RUN-A=0.12 --i-lim RUN-B=0.25 \
      --fit "RUN-A=<RUN-A fit csv>" --fit "RUN-B=${STEM8}_dshape_n0_asym_fast_650.csv" \
      --c-T RUN-A=3.0e4 --c-T RUN-B=3.0e4 --out runs/ELT_memory
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
RUN_COLORS = ["#257de0", "#f47230", "#00b894", "#c2468f"]
MARKERS = ["o", "^", "D", "P"]


def kv(items, cast=str, files=False):
    out = {}
    for s in items:
        k, v = s.split("=", 1)
        if not v.strip():
            print(f"warning: no value given for {k} ('{s}'), skipped", flush=True)
            continue
        if files:
            import os
            if not os.path.exists(v):
                print(f"warning: {v} not found ({k}), skipped", flush=True)
                continue
        out[k] = cast(v)
    return out


def hold_window(g):
    """Start of the hold (current on) within the record before the interrupt; False if the file cuts it off."""
    pre = g[g.t_rel < -0.05]
    I_on = float(g[(g.t_rel > -2) & (g.t_rel < -0.1)].I.abs().median())
    on = (pre.I.abs() > 0.5 * I_on).values
    k = len(on) - 1
    while k > 0 and on[k - 1]:
        k -= 1
    return float(pre.t_rel.values[k]), I_on, k > 0


def rest_window(g):
    post = g[g.t_rel > 0]
    back = post[post.I.abs() > 0.5]
    t1 = float(back.t_rel.min()) if len(back) else float(post.t_rel.max())
    return post[post.t_rel < t1 - 0.05], t1


def v_at(r, t, w):
    s = r[(r.t_rel >= t - w) & (r.t_rel <= t + w)]
    return float(s.V.mean()) if len(s) else np.nan


def tail(r, t_min=0.3, per_decade=8, min_n=5):
    """-dV/dln t from log-spaced bin means of the rest (offset-free: a constant baseline drops out)."""
    t, v = r.t_rel.values, r.V.values
    t_max = t.max()
    if t_max < 3 * t_min:
        return pd.DataFrame()
    edges = np.logspace(np.log10(t_min), np.log10(t_max), int(per_decade * np.log10(t_max / t_min)) + 1)
    idx = np.digitize(t, edges) - 1
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() >= min_n:
            rows.append((np.exp(np.mean(np.log(t[m]))), v[m].mean(), v[m].std() / np.sqrt(m.sum())))
    if len(rows) < 3:
        return pd.DataFrame()
    tb, vb, eb = map(np.array, zip(*rows))
    lt = np.log(tb)
    s = -np.diff(vb) / np.diff(lt)
    es = np.hypot(eb[1:], eb[:-1]) / np.diff(lt)
    return pd.DataFrame(dict(t_mid=np.exp(0.5 * (lt[1:] + lt[:-1])), minus_dVdlnt=s, err=es))


def model_tails(path):
    """-dV/dln t of the fitted model and of the fitted data, from a _curves.npz (p{k}_t, p{k}_V, p{k}_model)."""
    z = np.load(path)
    out = {}
    for key in z.files:
        if key.endswith("_model"):
            k = int(key[1:-6])
            t = z[f"p{k}_t"]
            for what in ("model", "V"):
                v = z[f"p{k}_{what}"]
                m = t > 0
                df = tail(pd.DataFrame(dict(t_rel=t[m], V=v[m])), t_min=max(0.05, float(t[m].min())), per_decade=6, min_n=1)
                out[(k, what)] = df
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="'LABEL=FILE=AREA_m2' (repeat)")
    ap.add_argument("--i-lim", action="append", default=[], help="'LABEL=A/cm2': pulses above it drawn hollow")
    ap.add_argument("--fit", action="append", default=[], help="'LABEL=CSV' fit with per-pulse delta (and V0)")
    ap.add_argument("--c-T", action="append", default=[], help="'LABEL=mol/m3' to compute K = c_T D / delta")
    ap.add_argument("--curves", action="append", default=[],
                    help="'LABEL=NPZ' _curves.npz of a fit: its model's -dV/dln t is drawn over the data (black)")
    ap.add_argument("--t-fixed", type=float, default=150.0, help="s after the interrupt for the common rest voltage")
    ap.add_argument("--tau-ref", type=float, default=100.0, help="s, exponential cut-off drawn for reference")
    ap.add_argument("--pair-tol", type=float, default=0.05, help="relative current difference counted as repeat")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    lims, fits, cts, crv = kv(a.i_lim, float), kv(a.fit, files=True), kv(a.c_T, float), kv(a.curves, files=True)

    rest_rows, tail_rows = [], []
    for spec in a.run:
        label, path, area = spec.split("=")
        area_cm2 = float(area) * 1e4
        d = pd.read_csv(path)
        Q = 0.0
        for k in sorted(d.pulse.unique()):
            g = d[d.pulse == k].sort_values("t_rel")
            t0, I_on, complete = hold_window(g)
            h = g[(g.t_rel >= t0) & (g.t_rel < 0)]
            Q += float(np.trapezoid(h.I.abs().values, h.t_rel.values)) / area_cm2
            r, t1 = rest_window(g)
            i = I_on / area_cm2
            row = dict(run=label, pulse=k, i_A_cm2=i, hold_s=-t0, hold_complete=complete, Q_cum_C_cm2=Q, rest_s=t1 - 0.05,
                       V_hold_end=float(g[(g.t_rel > -5.2) & (g.t_rel < -0.2)].V.mean()),
                       V_1s=v_at(r, 1.0, 0.1), V_10s=v_at(r, 10.0, 0.5),
                       V_tfixed=v_at(r, a.t_fixed, 2.5) if t1 > a.t_fixed + 3 else np.nan,
                       V_rest_end=float(r[r.t_rel > r.t_rel.max() - 5].V.mean()),
                       above_lim=label in lims and i > lims[label])
            rest_rows.append(row)
            tdf = tail(r)
            if len(tdf):
                tdf.insert(0, "pulse", k)
                tdf.insert(0, "run", label)
                tdf["i_A_cm2"], tdf["hold_s"] = i, -t0
                tail_rows.append(tdf)
            if not complete:
                print(f"{label} pulse {k}: hold starts before the file does -> charge is a lower bound", flush=True)
    rest = pd.DataFrame(rest_rows)
    tails = pd.concat(tail_rows, ignore_index=True) if tail_rows else pd.DataFrame()

    pd.set_option("display.width", 200)
    print(f"\n1. rest voltages (mV) against cumulative charge; t_fixed = {a.t_fixed:g} s")
    show = rest.copy()
    for c in ["V_hold_end", "V_1s", "V_10s", "V_tfixed", "V_rest_end"]:
        show[c] = 1e3 * show[c]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    pair_rows = []
    for label, path in fits.items():
        f = pd.read_csv(path)
        if "holdout" in f:
            f = f[f.holdout != True]  # noqa: E712
        icol = "i_A_cm2" if "i_A_cm2" in f else None
        if icol is None and "i_on_A_m2" in f:
            f["i_A_cm2"], icol = f.i_on_A_m2 / 1e4, "i_A_cm2"
        D = f["D_Al0"] if "D_Al0" in f else f.get("D_al")
        f = f.sort_values("pulse").reset_index(drop=True)
        for side in ("c", "a"):
            if f"K_{side}" not in f and D is not None and label in cts and f"delta_{side}_m" in f:
                f[f"K_{side}"] = cts[label] * D / f[f"delta_{side}_m"]
        used = set()
        for j in range(len(f)):
            for m in range(j + 1, len(f)):
                ij, im = f.loc[j, icol], f.loc[m, icol]
                if m in used or abs(im - ij) > a.pair_tol * ij:
                    continue
                used.add(m)
                row = dict(run=label, first=int(f.loc[j, "pulse"]), later=int(f.loc[m, "pulse"]), i_A_cm2=ij)
                for c in ["K_c", "K_a", "delta_c_m", "delta_a_m"]:
                    if c in f:
                        row[c + "_ratio"] = f.loc[m, c] / f.loc[j, c]
                if "V0" in f:
                    row["V0_first_mV"], row["V0_later_mV"] = 1e3 * f.loc[j, "V0"], 1e3 * f.loc[m, "V0"]
                pair_rows.append(row)
                break
    pairs = pd.DataFrame(pair_rows)
    if len(pairs):
        print("\n3. repeated-current pairs: later / first (1 = no memory)")
        print(pairs.to_string(index=False, float_format=lambda x: f"{x:.3g}"))

    if len(tails):
        print("\n2. tail slope d ln(-dV/dln t) / d ln t over the last decade of each rest "
              "(-0.5 semi-infinite diffusion; << -1 exponential cut-off; ~0 or > 0 drift)")
        for (label, k), q in tails.groupby(["run", "pulse"], sort=False):
            q = q[(q.t_mid > q.t_mid.max() / 10) & (q.minus_dVdlnt > 2 * q.err)]
            if len(q) >= 3:
                p = np.polyfit(np.log(q.t_mid), np.log(q.minus_dVdlnt), 1)
                print(f"  {label} pulse {k:2d} (i {q.i_A_cm2.iloc[0]:.3f}): slope {p[0]:+.2f} "
                      f"over {q.t_mid.min():.0f}-{q.t_mid.max():.0f} s")
            else:
                print(f"  {label} pulse {k:2d}: tail below noise over the last decade")

    rest.to_csv(a.out + "_rest.csv", index=False, float_format="%.6g")
    if len(tails):
        tails.to_csv(a.out + "_tail.csv", index=False, float_format="%.6g")
    if len(pairs):
        pairs.to_csv(a.out + "_pairs.csv", index=False, float_format="%.6g")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    runs = [s.split("=")[0] for s in a.run]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for n, (c, title) in enumerate([("V_10s", "10 s after the interrupt"),
                                    ("V_tfixed", f"{a.t_fixed:g} s after the interrupt"),
                                    ("V_rest_end", "end of the rest")]):
        for q, label in enumerate(runs):
            s = rest[rest.run == label]
            col = RUN_COLORS[q % 4]
            ax[n].plot(s.Q_cum_C_cm2, 1e3 * s[c], "-", color=col, lw=1, alpha=0.5)
            for above in (False, True):
                ss = s[s.above_lim == above]
                ax[n].plot(ss.Q_cum_C_cm2, 1e3 * ss[c], MARKERS[q % 4], ms=6, color=col,
                           mfc="white" if above else col, mew=1.5, ls="none",
                           label=f"{label}" + (" (above i_lim)" if above else "") if n == 0 and len(ss) else None)
            for _, r in s.iterrows():
                ax[n].annotate(str(int(r.pulse)), (r.Q_cum_C_cm2, 1e3 * r[c]), xytext=(3, 3),
                               textcoords="offset points", fontsize=6, color=INK2)
        ax[n].set_title(f"Rest voltage, {title}", color=INK)
        ax[n].set_xlabel("cumulative charge (C/cm²)")
        ax[n].set_ylabel("V (mV)")
        ax[n].grid(True, color=GRID, lw=0.6)
    ax[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(a.out + "_rest.png", dpi=150)

    if len(tails):
        fig, ax = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 4.0), squeeze=False)
        for q, label in enumerate(runs):
            axq = ax[0, q]
            tq = tails[tails.run == label]
            below = sorted(tq[~tq.pulse.isin(rest[(rest.run == label) & rest.above_lim].pulse)].pulse.unique())
            cmap = matplotlib.colormaps["Blues"]
            for m, k in enumerate(sorted(tq.pulse.unique())):
                s = tq[(tq.pulse == k) & (tq.minus_dVdlnt > 2 * tq.err)]
                if k in below:
                    col = cmap(0.35 + 0.65 * (below.index(k) / max(1, len(below) - 1)))
                    axq.loglog(s.t_mid, 1e3 * s.minus_dVdlnt, "-", color=col, lw=2.2 if k == below[0] else 1.4,
                               label=f"pulse {k} ({s.i_A_cm2.iloc[0]:.3f})" if len(s) else None)
                else:
                    axq.loglog(s.t_mid, 1e3 * s.minus_dVdlnt, "--", color="#9c9c9c", lw=1,
                               label=f"pulse {k} (above i_lim)" if len(s) else None)
            if label in crv:
                first = True
                for (k, what), md in model_tails(crv[label]).items():
                    if what == "model" and len(md):
                        md = md[md.minus_dVdlnt > 0]
                        axq.loglog(md.t_mid, 1e3 * md.minus_dVdlnt, "-", color=INK, lw=0.8,
                                   label="fitted model" if first else None)
                        first = False
            s0 = tq[(tq.pulse == (below[0] if below else tq.pulse.min())) & (tq.minus_dVdlnt > 0)]
            if len(s0):
                t_ref = np.logspace(np.log10(s0.t_mid.min()), np.log10(tq.t_mid.max()), 100)
                anchor = s0.iloc[np.argmin(abs(np.log(s0.t_mid / 10)))]
                y0, t0 = 1e3 * anchor.minus_dVdlnt, anchor.t_mid
                axq.loglog(t_ref, y0 * (t_ref / t0) ** -0.5, ":", color=INK, lw=1.2, label="t^-1/2 (semi-infinite)")
                axq.loglog(t_ref, y0 * (t_ref / t0) ** -0.5 * np.exp(-(t_ref - t0) / a.tau_ref), "-.", color=INK2,
                           lw=1.2, label=f"cut-off, tau {a.tau_ref:g} s")
            axq.set_ylim(bottom=max(1e-3, 0.3 * 1e3 * tq.err.median()))
            axq.set_title(f"{label}: tail of the rest relaxation", color=INK)
            axq.set_xlabel("time after the interrupt (s)")
            axq.set_ylabel("-dV/d ln t (mV)")
            axq.grid(True, which="major", color=GRID, lw=0.6)
            axq.legend(frameon=False, fontsize=6, loc="lower left", ncol=2)
        fig.tight_layout()
        fig.savefig(a.out + "_tail.png", dpi=150)

    print(f"\nwrote {a.out}_rest.csv/.png" + (f", {a.out}_tail.csv/.png" if len(tails) else "")
          + (f", {a.out}_pairs.csv" if len(pairs) else ""))


if __name__ == "__main__":
    main()