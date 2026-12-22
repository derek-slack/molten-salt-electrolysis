"""
compare_bracket_voltage.py - measured hold voltages against the 3D model (laplace_conc, physics capacities).

Per pulse (its own interrupt at t_rel = 0 in the interrupt file):
  I        mean current over the last 5 s of the hold
  V_on     mean voltage over the same window
  V_ocv    mean voltage over the 5 s before that hold's current-on
  V_0p     voltage 40 ms after the interrupt (ohmic drop gone, concentration overpotential still present)
  R_ohm    (V_on - V_0p) / I            (includes leads and anything faster than 40 ms)
  eta      V_0p - V_ocv                 (concentration overpotential, both electrodes, plus anything slower than 40 ms)
Model: laplace_conc's <out>_conc.csv files, one per boundary-layer thickness delta, read from the number after
"_d" in the file name (e.g. bracket_RUN-A_d130_conc.csv). eta_a + eta_c and R_melt at its currents, interpolated
in I through (0, 0); rows past the first-salt onset are kept but marked. If the model used --r-int, its eta includes
the surface resistance, like the measured eta.

    python -m mselec.plotting.compare_bracket_voltage \\
        --run RUN-A RUN-A_interrupts.csv.gz 29.6 "logs/bracket_RUN-A_d*_conc.csv" \\
        --run RUN-B RUN-B_interrupts.csv.gz 48.0 "logs/bracket_RUN-B_d*_conc.csv" [--deltas 100,130,175] \\
        --out figs/bracket_voltage.png
The interrupts files (data_prep/trim_interrupts) need --pre long enough to include each hold's start and 5 s before
it. Prints a table per run and writes one figure: eta vs I and R_ohm vs I, one column per run.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd


def measured(fn):
    d = pd.read_csv(fn)
    rows = []
    for p, g in d.groupby("pulse"):
        g = g.sort_values("t_rel")
        t, V, I = (g[c].to_numpy(float) for c in ("t_rel", "V", "I"))
        aI = np.abs(I)
        if (aI > 1).sum() < 50:
            continue
        on = aI > 0.5 * np.median(aI[aI > 1])
        k = np.flatnonzero(on & (t < 0))
        if not len(k):
            continue
        j = k[-1]                                          # last on-sample before the interrupt
        i0 = j
        while i0 > 0 and on[i0 - 1]:
            i0 -= 1
        t_on = t[i0]
        hold = (t > -5.0) & (t < -0.2)
        pre = (t > t_on - 5.0) & (t < t_on - 0.5)
        post = np.flatnonzero(t >= 0.04)
        if hold.sum() < 10 or pre.sum() < 10 or not len(post):
            continue
        Ih, Von, Voc, V0 = I[hold].mean(), V[hold].mean(), V[pre].mean(), V[post[0]]
        rows.append(dict(pulse=p, I=Ih, hold_s=-t_on, V_on=Von, V_ocv=Voc, V_0p=V0,
                         R_ohm_mOhm=1e3 * (Von - V0) / Ih, eta_mV=1e3 * (V0 - Voc)))
    return pd.DataFrame(rows)


def model(pattern, deltas):
    out = {}
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no model files match {pattern}")
    for f in files:
        m = re.search(r"_d(\d+)_", os.path.basename(f))
        if not m:
            raise SystemExit(f"{f}: no _d<delta>_ in the file name")
        dl = int(m[1])
        if deltas and dl not in deltas:
            continue
        t = pd.read_csv(f)
        is_on = t["onset"].fillna(False).astype(bool) if "onset" in t else pd.Series(False, index=t.index)
        on = t[is_on]                                      # the onset row (laplace_conc --onset), if any
        t = t[~is_on].sort_values("I_A")
        out[dl] = dict(I=t.I_A.to_numpy(), eta=1e3 * (t.eta_a_V + t.eta_c_V).to_numpy(),
                       R=t.R_melt_mOhm.to_numpy(), onset=float(on.I_A.iloc[0]) if len(on) else np.nan)
    return dict(sorted(out.items()))


def interp(Iq, I, y):
    return np.interp(Iq, np.r_[0.0, I], np.r_[0.0, y])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=4, action="append", required=True, metavar=("NAME", "INTERRUPTS", "AREA_CM2", "MODEL_GLOB"),
                    help="one run: name, interrupts file, recorded area (cm2), glob of its laplace_conc _conc.csv files")
    ap.add_argument("--deltas", default="", help="comma list of delta (um) to show; default all found")
    ap.add_argument("--out", required=True, help="figure file, e.g. figs/bracket_voltage.png")
    a = ap.parse_args(argv)
    deltas = [int(x) for x in a.deltas.split(",") if x.strip()]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, len(a.run), figsize=(6 * len(a.run), 8.5), squeeze=False)
    for col, (run, fn, area, pattern) in enumerate(a.run):
        area = float(area)
        m, M = measured(fn), model(pattern, deltas)
        if m.empty:
            raise SystemExit(f"{fn}: no pulse with a full hold and 5 s before it (trim with a longer --pre)")
        print(f"\n=== {run} (recorded area {area} cm2) ===")
        hdr = "  pulse    I(A)  J(A/cm2)  hold(s)  R_ohm(mOhm)  eta_meas(mV)  " + "  ".join(f"eta_d{d}" for d in M)
        print(hdr)
        for _, r in m.iterrows():
            em = "  ".join(f"{interp(r.I, M[d]['I'], M[d]['eta']):8.1f}" + ("*" if r.I >= M[d]["onset"] else " ")
                           for d in M)
            print(f"  {int(r.pulse):5d} {r.I:7.2f} {r.I / area:8.3f} {r.hold_s:8.0f} {r.R_ohm_mOhm:11.1f} "
                  f"{r.eta_mV:12.1f}  {em}")
        print("  * = at or above the model's first-salt onset for that delta; model R_melt (mOhm): "
              + ", ".join(f"d{d} {np.median(M[d]['R']):.1f}" for d in M))
        cmap = plt.cm.viridis(np.linspace(0.15, 0.85, max(len(M), 1)))
        ax = axs[0, col]
        Ig = np.linspace(0, max(m.I.max() * 1.05, 1), 200)
        for c, (d, mm) in zip(cmap, M.items()):
            ax.plot(Ig, interp(Ig, mm["I"], mm["eta"]), color=c, lw=1.8, label=f"model, delta {d} um")
            if np.isfinite(mm["onset"]):
                ax.plot(mm["onset"], interp(mm["onset"], mm["I"], mm["eta"]), "o", mfc="white", mec=c, ms=7)
        ax.scatter(m.I, m.eta_mV, color="0.15", s=28, zorder=5, label="measured (40 ms after interrupt)")
        for _, r in m.iterrows():
            ax.annotate(str(int(r.pulse)), (r.I, r.eta_mV), xytext=(4, 3), textcoords="offset points", fontsize=8,
                        color="0.35")
        ax.set_title(f"{run}: surface overpotential (concentration + r_int if the run used --r-int)")
        ax.set_xlabel("Current (A)")
        ax.set_ylabel("eta_a + eta_c, 40 ms after interrupt (mV)")
        ax.legend(fontsize=8, frameon=False)
        ax = axs[1, col]
        ax.scatter(m.I, m.R_ohm_mOhm, color="0.15", s=28, zorder=5, label="measured (instant jump / I)")
        Rmax = m.R_ohm_mOhm.max()
        for c, (d, mm) in zip(cmap, M.items()):
            ax.plot(np.r_[0, mm["I"]], np.r_[mm["R"][0], mm["R"]], color=c, lw=1.5, label=f"model melt, delta {d} um")
            Rmax = max(Rmax, mm["R"].max())
        ax.set_title(f"{run}: ohmic resistance")
        ax.set_xlabel("Current (A)")
        ax.set_ylabel("R (mOhm)")
        ax.set_ylim(0, 1.15 * Rmax)
        ax.legend(fontsize=8, frameon=False)
    fig.text(0.5, 0.005, "Open circles: model first-salt onset. Measured eta includes processes slower than 40 ms "
             "(the fast relaxation and any surface layer); measured R includes leads.", ha="center", fontsize=9,
             color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=170)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()