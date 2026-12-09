"""One relaxation and its fit, labelled with the fitted boundary layers: data, model, residual.

Reads a fit_elt_dshape.py (or fit_elt_cathode.py) CSV and its _curves.npz. Default pulse: the highest-current pulse
of the fit. The label box gives the current density, delta_c and delta_a (effective, including a porous layer if the
fit has one), D_Al at x_b, K_c and K_a, the steady surface compositions, the fast term if present, and the rms. With a
fast term the model is also shown split into its boundary-layer part and the fast part.

No JAX, seconds. Usage (from the repository root):
  $JPY saltdb/plotting/plot_single_relaxation.py --fit "${STEM}_dshape_n0_asym_fast_diag.csv" --c-T 3.0e4 \
      --T-C 655 --label "asymmetric layers + fast term" --out runs/RUN-A/RUN_A_best_relaxation
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
MODEL, RESID, FAST = "#257de0", "#f47230", "#00b894"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", required=True)
    ap.add_argument("--curves", help="default: next to --fit")
    ap.add_argument("--pulse", type=int, help="default: the highest-current fitted pulse")
    ap.add_argument("--c-T", type=float, required=True)
    ap.add_argument("--T-C", type=float, required=True)
    ap.add_argument("--x-b", type=float, default=0.44)
    ap.add_argument("--label", default="boundary-layer model", help="model name for the legend and title")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    P = pd.read_csv(a.fit)
    if "holdout" in P:
        P = P[P["holdout"] != True]  # noqa: E712
    if "D_Al0" not in P and {"D_eff", "t_al"} <= set(P):
        P["D_Al0"] = P["D_eff"] / (1 - P["t_al"])
    P = P.set_index("pulse")
    k = a.pulse if a.pulse is not None else int(P["i_A_cm2"].idxmax())
    r = P.loc[k]
    C = np.load(a.curves or a.fit.replace(".csv", "_curves.npz"))
    t, V, M = C[f"p{k}_t"], C[f"p{k}_V"], C[f"p{k}_model"]

    D = float(r["D_Al0"])
    dxp = a.fit.replace(".csv", "_Dx.csv")
    gp = "n_beta" in P and int(P["n_beta"].iloc[0]) > 0 and os.path.exists(dxp)
    if gp:
        X = pd.read_csv(dxp)
        D = float(np.exp(np.interp(a.x_b, X["x"], np.log(X["D_Al"]))))
    dc = float(r["delta_c_eff_m"] if "delta_c_eff_m" in r and np.isfinite(r["delta_c_eff_m"]) else r["delta_c_m"])
    da = float(r["delta_a_eff_m"] if "delta_a_eff_m" in r and np.isfinite(r["delta_a_eff_m"]) else r["delta_a_m"])
    A = float(r["A_fast"]) if "A_fast" in r and np.isfinite(r["A_fast"]) else 0.0
    tau = float(P["tau_f"].iloc[0]) if "tau_f" in P else np.nan
    rms = float(r["rms_mV"])
    lines = [f"i = {r['i_A_cm2']:.3f} A/cm²",
             f"δ_c = {1e6 * dc:.0f} µm  (cathode)",
             f"δ_a = {1e6 * da:.0f} µm  (anode)",
             f"D_Al = {D:.2g} m²/s" + ("  (GP, at x_b)" if gp else ""),
             f"K_c = {1e3 * a.c_T * D / dc:.2f}, K_a = {1e3 * a.c_T * D / da:.2f}  (10⁻³ mol m⁻² s⁻¹)",
             f"surface x_c = {r['x_c']:.3f}, x_a = {r['x_a']:.3f}  (bulk {a.x_b:.3f})"]
    if "L_p_m" in P and np.isfinite(P["L_p_m"].iloc[0]):
        lines.append(f"porous layer {1e6 * float(P['L_p_m'].iloc[0]):.1f} µm, D × {float(P['f_p'].iloc[0]):.3g}")
    if A:
        lines.append(f"fast term {1e3 * A:.0f} mV, τ_f = {tau:.2g} s")
    lines.append(f"rms misfit {rms:.2f} mV")
    print(f"pulse {k}:\n  " + "\n  ".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 1, figsize=(7.5, 6.4), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.2]))
    ax[0].plot(t, 1e3 * V, "o", ms=2.5, color=INK2, alpha=0.6, mec="none", label="data (0.5 s bins)")
    ax[0].plot(t, 1e3 * M, color=MODEL, lw=2.2, label=f"model: {a.label}")
    if A and np.isfinite(tau):
        fast = A * np.exp(-t / tau)
        ax[0].plot(t, 1e3 * (M - fast), color=MODEL, lw=1.3, ls=(0, (4, 2)), label="boundary layers alone")
        ax[0].plot(t, 1e3 * fast, color=FAST, lw=1.3, ls=(0, (4, 2)), label="fast term alone")
    ax[0].text(0.98, 0.97, "\n".join(lines), transform=ax[0].transAxes, ha="right", va="top", fontsize=8.8,
               color=INK, linespacing=1.45,
               bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=GRID, lw=1))
    ax[0].legend(loc="lower left", fontsize=8.5, frameon=False)
    ax[0].set_ylabel("cell voltage after interrupt (mV)")
    ax[1].plot(t, 1e3 * (V - M), color=RESID, lw=1.6)
    ax[1].axhline(0, color=INK2, lw=0.9)
    ax[1].set_ylabel("data − model (mV)")
    ax[1].set_xlabel("time after interrupt (s)")
    for axx in ax:
        axx.set_xscale("log")
        axx.grid(True, color=GRID, lw=0.6)
        axx.set_axisbelow(True)
    ax[0].set_title(f"RUN-A pulse {k}, {r['i_A_cm2']:.3f} A/cm², {a.T_C:g} °C: relaxation and fit", loc="left",
                    fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=170)
    print(f"wrote {a.out}.png")


if __name__ == "__main__":
    main()
