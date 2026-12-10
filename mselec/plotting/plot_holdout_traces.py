"""Every relaxation of a fit with held-out pulses: trained pulses and predictions side by side, residuals below.

Reads a fit_elt_dshape.py CSV run with --holdout (one or several pulses) and its _curves.npz. Trained pulses are drawn
as fits; held-out pulses as predictions (shared transport fixed from the trained pulses, only the layer thicknesses
and V0 refitted). Pulses above --i-lim are flagged: the model has no salt film, so it is expected to fail there.

No JAX, seconds. Usage (from the repository root):
  $JPY saltdb/plotting/plot_holdout_traces.py --fit "${STEM}_dshape_n3_asym_ho5-6_gp.csv" --T-C 655 \
      --i-lim 0.18 --label "GP D(x), asymmetric layers" --out runs/RUN-A/RUN_A_gp_holdout
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

INK, INK2, GRID, WARN = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#b5450b"
FIT, PRED = "#257de0", "#f47230"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", required=True)
    ap.add_argument("--T-C", type=float, required=True)
    ap.add_argument("--i-lim", type=float, help="limiting current density (A/cm2): pulses above it are flagged")
    ap.add_argument("--label", default="boundary-layer model")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    P = pd.read_csv(a.fit)
    if "holdout" not in P:
        P["holdout"] = False
    P["holdout"] = P["holdout"].astype(str).str.lower().isin(["true", "1", "1.0"])
    P = P.sort_values("pulse").set_index("pulse")
    C = np.load(a.fit.replace(".csv", "_curves.npz"))
    ks = [int(k) for k in P.index if f"p{int(k)}_t" in C.files]
    trained = [k for k in ks if not P.loc[k, "holdout"]]
    held = [k for k in ks if P.loc[k, "holdout"]]
    print(f"trained on {trained}; predicted {held}")
    for k in ks:
        r = P.loc[k]
        print(f"  pulse {k}: {'predicted' if r['holdout'] else 'fitted   '} i {r['i_A_cm2']:.3f} A/cm2, "
              f"delta_c {1e6 * r['delta_c_m']:.0f} um, delta_a {1e6 * r['delta_a_m']:.0f} um, rms {r['rms_mV']:.2f} mV")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    n = len(ks)
    fig, ax = plt.subplots(2, n, figsize=(3.1 * n, 5.8), sharex=True, squeeze=False,
                           gridspec_kw=dict(height_ratios=[3, 1.3]))
    below = [k for k in ks if a.i_lim is None or P.loc[k, "i_A_cm2"] <= a.i_lim] or ks
    lo = min(1e3 * float(np.min(C[f"p{k}_V"] - C[f"p{k}_model"])) for k in below)
    hi = max(1e3 * float(np.max(C[f"p{k}_V"] - C[f"p{k}_model"])) for k in below)
    for j, k in enumerate(ks):
        r = P.loc[k]
        t, V, M = C[f"p{k}_t"], C[f"p{k}_V"], C[f"p{k}_model"]
        col = PRED if r["holdout"] else FIT
        above = a.i_lim is not None and r["i_A_cm2"] > a.i_lim
        top, bot = ax[0, j], ax[1, j]
        top.plot(t, 1e3 * V, "o", ms=1.9, color=INK2, alpha=0.5, mec="none")
        top.plot(t, 1e3 * M, color=col, lw=2.0, ls="-" if not r["holdout"] else (0, (5, 2)))
        role = "held out: predicted" if r["holdout"] else "trained: fitted"
        top.set_title(f"pulse {k}: {r['i_A_cm2']:.3f} A/cm²\n{role}" + ("\nabove i_lim" if above else ""),
                      loc="left", fontsize=9, color=WARN if above else INK)
        top.text(0.96, 0.96, f"δ_c {1e6 * r['delta_c_m']:.0f} µm\nδ_a {1e6 * r['delta_a_m']:.0f} µm\n"
                             f"rms {r['rms_mV']:.1f} mV", transform=top.transAxes, ha="right", va="top", fontsize=8,
                 color=INK, linespacing=1.35, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID, lw=1))
        bot.plot(t, 1e3 * (V - M), color=col, lw=1.4)
        bot.axhline(0, color=INK2, lw=0.8)
        if not above:  # common residual scale below i_lim; pulses above it keep their own (much larger) scale
            bot.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        bot.set_xlabel("time after interrupt (s)")
        for axx in (top, bot):
            axx.set_xscale("log")
            axx.grid(True, color=GRID, lw=0.5)
            axx.set_axisbelow(True)
            if above:
                axx.set_facecolor("#fbf1ec")
    ax[0, 0].set_ylabel("cell voltage after interrupt (mV)")
    ax[1, 0].set_ylabel("data − model (mV)\n(own scale above i_lim)")
    h = [plt.Line2D([], [], marker="o", ls="none", color=INK2, ms=4, label="data"),
         plt.Line2D([], [], color=FIT, lw=2, label=f"fitted (trained on pulses {', '.join(map(str, trained))})"),
         plt.Line2D([], [], color=PRED, lw=2, ls=(0, (5, 2)), label="predicted (transport fixed; layers, V0 refitted)")]
    fig.legend(handles=h, loc="upper right", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.995, 0.995))
    fig.suptitle(f"RUN-A, {a.T_C:g} °C: {a.label}" + (f"; shaded: above i_lim ≈ {a.i_lim:g} A/cm² (no film in "
                                                        f"the model)" if a.i_lim else ""),
                 x=0.01, ha="left", fontsize=10.5, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(a.out + ".png", dpi=170)
    print(f"wrote {a.out}.png")


if __name__ == "__main__":
    main()
