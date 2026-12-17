"""K, delta and R_Omega for every pulse against current density, one run per figure.

Panels: (1) transport coefficients K_c, K_a (log); (2) boundary-layer thicknesses delta_c, delta_a; (3) ohmic
resistance R_Omega. Filled markers: the transient fit (pulses it was fitted to); diamonds: its hold-out pulse(s);
R_Omega for every pulse from the elt_timeseries.py CSV (--procedure; hollow above the band), else from the fit
windows.
Band: --band lo,hi (A/cm2), the range where the limit is uncertain (e.g. anode to cathode i_lim).

No JAX, seconds. Usage (from the repository root):
  $JPY mselec/plotting/plot_k_delta_r_vs_i.py --name "RUN-B , 650 °C" \
      --fit "${STEM8}_dshape_n0_asym_ho6_nofast_t3.csv" --procedure "${STEM8}_timeseries_procedure.csv" \
      --c-T 3.0e4 --band 0.22,0.27 --out runs/RUN-B/RUN_B_K_delta_R
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
CATH, ANOD, PROC = "#257de0", "#f47230", "#555555"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="figure title, e.g. 'RUN-B , 650 °C'")
    ap.add_argument("--fit", required=True, help="fit_elt_dshape.py CSV (delta per pulse, D_Al0, holdout rows)")
    ap.add_argument("--procedure", help="elt_timeseries.py CSV: R_ohm and K_c for every pulse")
    ap.add_argument("--c-T", type=float, required=True, help="mol/m3, for K = c_T D / delta")
    ap.add_argument("--band", required=True, help="lo,hi A/cm2: range where the limit is uncertain")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    lo, hi = map(float, a.band.split(","))

    f = pd.read_csv(a.fit)
    if "i_A_cm2" not in f and "i_on_A_m2" in f:
        f["i_A_cm2"] = f.i_on_A_m2 / 1e4
    D = float(f["D_Al0"].iloc[0]) if "D_Al0" in f else float(f["D_al"].iloc[0])
    ho = f["holdout"].fillna(False).astype(bool) if "holdout" in f else pd.Series(False, index=f.index)
    for s in ("c", "a"):
        f[f"K_{s}"] = a.c_T * D / f[f"delta_{s}_m"]
    P = None
    if a.procedure and os.path.exists(a.procedure):
        P = pd.read_csv(a.procedure).sort_values("i_A_cm2")
        P["delta_c_app_m"] = a.c_T * D / P["K_c"]
    elif a.procedure:
        print(f"--procedure {a.procedure} not found: R_Omega from the fit's own windows only")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    imax = max(f.i_A_cm2.max(), P.i_A_cm2.max() if P is not None else 0) * 1.08
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))

    def shade(x):
        x.axvspan(lo, hi, color="#f2c94c", alpha=0.35, lw=0, zorder=0)
        x.axvspan(hi, imax, color="#d9d9d9", alpha=0.45, lw=0, zorder=0)
        x.set_xlim(0, imax)
        x.grid(True, color=GRID, lw=0.6)
        x.set_xlabel("current density (A/cm²)")

    def series(x, col, y, fit_label, ho_label):
        q, h = f[~ho], f[ho]
        x.plot(q.i_A_cm2, y(q), "o", color=col, ms=7, label=fit_label, zorder=3)
        if len(h):
            x.plot(h.i_A_cm2, y(h), "D", color=col, mfc="white", mew=1.8, ms=7, label=ho_label, zorder=3)

    # K
    series(ax[0], CATH, lambda d: 1e3 * d.K_c, "K_c, fit", "K_c, hold-out")
    series(ax[0], ANOD, lambda d: 1e3 * d.K_a, "K_a, fit", "K_a, hold-out")
    if P is not None:
        b, u = P[P.i_A_cm2 <= hi], P[P.i_A_cm2 > hi]
    ax[0].set_yscale("log")
    ax[0].set_ylabel("K (10⁻³ mol m⁻² s⁻¹)")
    ax[0].set_title("Transport coefficient K = c_T D / δ", color=INK, loc="left")

    # delta
    series(ax[1], CATH, lambda d: 1e6 * d.delta_c_m, "δ_c, fit", "δ_c, hold-out")
    series(ax[1], ANOD, lambda d: 1e6 * d.delta_a_m, "δ_a, fit", "δ_a, hold-out")
    ax[1].set_ylabel("δ (µm)")
    ax[1].set_ylim(bottom=0)
    ax[1].set_title(f"Boundary-layer thickness (D = {D:.3g} m²/s)", color=INK, loc="left")

    # R_Omega
    if P is not None:
        ax[2].plot(b.i_A_cm2, 1e3 * b.R_ohm, "s-", color=PROC, ms=6, lw=1, label="R_Ω, below the limit")
        ax[2].plot(u.i_A_cm2, 1e3 * u.R_ohm, "s", color=PROC, mfc="white", ms=6, label="R_Ω, above the limit")
        ax[2].plot(u.i_A_cm2, 1e3 * u.R_ohm, "-", color=PROC, lw=1, alpha=0.5)
    elif "R_ohm_sqrt" in f:
        ax[2].plot(f.i_A_cm2, 1e3 * f.R_ohm_sqrt, "s", color=PROC, ms=6, label="R_Ω, fit windows")
    ax[2].set_ylabel("R_Ω (mΩ)")
    ax[2].set_ylim(bottom=0)
    ax[2].set_title("Ohmic resistance R_Ω", color=INK, loc="left")

    from matplotlib.ticker import LogLocator, ScalarFormatter
    ax[0].yaxis.set_major_locator(LogLocator(base=10, subs=(1, 1.5, 2, 3, 5, 7)))
    ax[0].yaxis.set_minor_locator(LogLocator(base=10, subs=()))
    ax[0].yaxis.set_major_formatter(ScalarFormatter())
    for n, x in enumerate(ax):
        shade(x)
        x.legend(frameon=False, fontsize=7, loc="center right" if n == 0 else "lower right")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#f2c94c", alpha=0.5, label=f"limit uncertain ({lo:g}–{hi:g} A/cm²)"),
                        Patch(color="#d9d9d9", alpha=0.7, label="above the limit: boundary-layer model not valid")],
               loc="upper right", frameon=False, fontsize=8, ncol=2)
    fig.suptitle(a.name, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(a.out + ".png", dpi=170)

    rows = f[["pulse", "i_A_cm2", "K_c", "K_a", "delta_c_m", "delta_a_m"]].copy()
    rows["holdout"] = ho.values
    if P is not None:
        rows = rows.merge(P[["pulse", "R_ohm", "K_c", "delta_c_app_m"]].rename(columns={"K_c": "K_c_proc"}),
                          on="pulse", how="outer").sort_values("pulse")
    rows.to_csv(a.out + ".csv", index=False, float_format="%.5g")
    print(rows.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nwrote {a.out}.png, {a.out}.csv")


if __name__ == "__main__":
    main()