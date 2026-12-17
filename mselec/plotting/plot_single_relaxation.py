"""One relaxation and its fit by each method, side by side, labelled with the fitted boundary layers.

--fit "LABEL=CSV" (repeat, up to four): fit_elt_dshape.py (or fit_elt_cathode.py) CSVs, each with its _curves.npz.
Every method gets a column: data and model on top, residual below (shared axes, so misfits compare directly). The
label box gives the current density, delta_c and delta_a (effective, including a porous layer if the fit has one),
D_Al at x_b (from _Dx.csv for a GP fit), K_c and K_a, the steady surface compositions, the fast term if present, and
the rms over this pulse. With a fast term the model is also split into its boundary-layer and fast parts.
Default pulse: the highest-current pulse fitted by every method.

No JAX, seconds. Usage (from the repository root):
  $JPY mselec/plotting/plot_single_relaxation.py --c-T 3.0e4 --T-C 655 \
      --fit "symmetric, constant D=${STEM}_dshape_n0_tol.csv" \
      --fit "asymmetric, constant D=${STEM}_dshape_n0_asym_tol.csv" \
      --fit "GP D(x), asymmetric=${STEM}_dshape_n3_asym_tol.csv" \
      --fit "asymmetric + fast term=${STEM}_dshape_n0_asym_fast_diag.csv" \
      --out runs/RUN-A/RUN_A_relaxation_methods
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
PALETTE = ["#257de0", "#f47230", "#00b894", "#c2468f"]  # validated, all pairs
FAST = INK2


def read_fit(path):
    P = pd.read_csv(path)
    if "holdout" in P:
        P = P[P["holdout"] != True]  # noqa: E712
    if "D_Al0" not in P and {"D_eff", "t_al"} <= set(P):
        P["D_Al0"] = P["D_eff"] / (1 - P["t_al"])
    if "delta_a_m" not in P:
        P["delta_a_m"] = P["delta_c_m"]
    return P.set_index("pulse")


def describe(P, k, path, c_T, x_b, t, V, M):
    r = P.loc[k]
    D = float(r["D_Al0"])
    dxp = path.replace(".csv", "_Dx.csv")
    gp = "n_beta" in P and int(P["n_beta"].iloc[0]) > 0 and os.path.exists(dxp)
    if gp:
        X = pd.read_csv(dxp)
        D = float(np.exp(np.interp(x_b, X["x"], np.log(X["D_Al"]))))
    f = lambda c: float(r[c]) if c in r and np.isfinite(r[c]) else np.nan  # noqa: E731
    dc = f("delta_c_eff_m") if np.isfinite(f("delta_c_eff_m")) else f("delta_c_m")
    da = f("delta_a_eff_m") if np.isfinite(f("delta_a_eff_m")) else f("delta_a_m")
    A = f("A_fast") if np.isfinite(f("A_fast")) else 0.0
    tau = float(P["tau_f"].iloc[0]) if "tau_f" in P else np.nan
    rms = 1e3 * float(np.sqrt(np.mean((V - M) ** 2)))
    sym = np.isclose(dc, da)
    lines = [f"δ_c = δ_a = {1e6 * dc:.0f} µm" if sym else f"δ_c = {1e6 * dc:.0f} µm (cathode)",
             *([] if sym else [f"δ_a = {1e6 * da:.0f} µm (anode)"]),
             f"D_Al = {D:.2g} m²/s" + (" at x_b" if gp else ""),
             f"K_c = {1e3 * c_T * D / dc:.2f}" + ("" if sym else f", K_a = {1e3 * c_T * D / da:.2f}")
             + " ×10⁻³ mol/m²/s",
             f"x_c = {f('x_c'):.3f}, x_a = {f('x_a'):.3f}"]
    if "L_p_m" in P and np.isfinite(P["L_p_m"].iloc[0]):
        lines.append(f"porous {1e6 * float(P['L_p_m'].iloc[0]):.1f} µm, D × {float(P['f_p'].iloc[0]):.3g}")
    if A:
        lines.append(f"fast term {1e3 * A:.0f} mV, τ_f {tau:.2g} s")
    lines.append(f"rms {rms:.2f} mV")
    return lines, A, tau, rms


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", action="append", required=True, help="'LABEL=CSV' (repeat, up to four)")
    ap.add_argument("--pulse", type=int, help="default: the highest-current pulse fitted by every method")
    ap.add_argument("--c-T", type=float, required=True)
    ap.add_argument("--T-C", type=float, required=True)
    ap.add_argument("--x-b", type=float, default=0.44)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if len(a.fit) > len(PALETTE):
        raise SystemExit(f"at most {len(PALETTE)} methods")

    fits = []
    for s_ in a.fit:
        lab, _, path = s_.partition("=")
        fits.append((lab, path, read_fit(path), np.load(path.replace(".csv", "_curves.npz"))))
    common = set.intersection(*[set(P.index) for _, _, P, _ in fits])
    if not common:
        raise SystemExit("no pulse is fitted by every method")
    P0 = fits[0][2]
    k = a.pulse if a.pulse is not None else int(P0.loc[sorted(common)]["i_A_cm2"].idxmax())
    i = float(P0.loc[k, "i_A_cm2"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    n = len(fits)
    fig, ax = plt.subplots(2, n, figsize=(4.3 * n, 6.4), sharex=True, sharey="row", squeeze=False,
                           gridspec_kw=dict(height_ratios=[3, 1.2]))
    for j, (lab, path, P, C) in enumerate(fits):
        t, V, M = C[f"p{k}_t"], C[f"p{k}_V"], C[f"p{k}_model"]
        lines, A, tau, rms = describe(P, k, path, a.c_T, a.x_b, t, V, M)
        print(f"{lab}, pulse {k}:\n  " + "\n  ".join(lines))
        col = PALETTE[j]
        top, bot = ax[0, j], ax[1, j]
        top.plot(t, 1e3 * V, "o", ms=2.3, color=INK2, alpha=0.55, mec="none", label="data")
        top.plot(t, 1e3 * M, color=col, lw=2.2, label="model")
        if A and np.isfinite(tau):
            fast = A * np.exp(-t / tau)
            top.plot(t, 1e3 * (M - fast), color=col, lw=1.2, ls=(0, (4, 2)), label="boundary layers alone")
            top.plot(t, 1e3 * fast, color=FAST, lw=1.2, ls=(0, (4, 2)), label="fast term alone")
        top.text(0.97, 0.97, "\n".join(lines), transform=top.transAxes, ha="right", va="top", fontsize=8,
                 color=INK, linespacing=1.4, bbox=dict(boxstyle="round,pad=0.45", fc="white", ec=GRID, lw=1))
        top.legend(loc="lower left", fontsize=7.8, frameon=False)
        top.set_title(lab, loc="left", fontsize=10, color=col, fontweight="bold")
        bot.plot(t, 1e3 * (V - M), color=col, lw=1.5)
        bot.axhline(0, color=INK2, lw=0.9)
        bot.set_xlabel("time after interrupt (s)")
        for axx in (top, bot):
            axx.set_xscale("log")
            axx.grid(True, color=GRID, lw=0.6)
            axx.set_axisbelow(True)
    ax[0, 0].set_ylabel("cell voltage after interrupt (mV)")
    ax[1, 0].set_ylabel("data − model (mV)")
    fig.suptitle(f"RUN-A pulse {k}, {i:.3f} A/cm², {a.T_C:g} °C: one relaxation, four descriptions of the boundary "
                 f"layers", x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(a.out + ".png", dpi=170)
    print(f"wrote {a.out}.png")


if __name__ == "__main__":
    main()