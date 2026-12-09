"""Parameter sweeps for an ELT fit: steady surface composition and concentration voltage against current density, and
the cathode limiting current against the diffusivity (and boundary-layer thickness).

Steady boundary layers, as in Cell.steady with constant D: Phi is linear across each layer, and (1 - t_Al) cancels,
    Phi(x_c) = Phi(x_b) - i delta_c / (3F c_T D_Al,0),   Phi(x_a) = Phi(x_b) + i delta_a / (3F c_T D_Al,0)
    eta = (RT/3F) (1 - t_Al) int_{x_b}^{x_s} Phi'(x)/x dx,  V_conc = eta(x_a) - eta(x_c)
    i_lim,c = 3F (c_T D_Al,0 / delta_c) [Phi(x_b) - Phi(x_lo)]        (surface at the low liquidus edge)
The fitted amplitude fixes K = c_T D / delta independently of Gamma, so evaluating the 655 C fit with the 650 C
table is the first-order 650 C answer (only Phi(x) and the window change). The relaxation time fixes delta^2 / D.

Figure 1 (<out>_current.png): x_c, x_a against i with the liquid-window edges per temperature, and V_conc (plus
R_f i when the fit has a fast term) against i, with the measured overpotential at the interrupt (eta0 in the
fit's _curves.npz) per pulse. Vertical band: the dissolution-clock i_lim values (--i-lim).
Figure 2 (<out>_diffusivity.png): i_lim,c against D_Al,0 holding delta_c (slope 1) or holding the relaxation time
delta^2/D (slope 1/2), and the i_lim,c map over (D, delta) with the fitted point, the amplitude line (delta/D fixed,
which is an i_lim contour) and the relaxation-time line (delta^2/D fixed).

No JAX, seconds. Usage (from the repository root):
  $JPY saltdb/plotting/plot_param_sweeps.py --table logs/act_table.npz --T-C 650 655 \
      --fit "$STEM_dshape_n0_asym_fast_diag.csv" --first-fit logs/fit_run_a_p1_655.csv \
      --x-b 0.44 --c-T 3.0e4 --i-lim 0.15,0.17,0.19 --out runs/RUN-A/RUN_A_sweeps
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "diagnostics")))
from saltdb.diagnostics.film_checks import Thermo, edges_at  # noqa: E402

F, RG = 96485.33212, 8.314462618
CATH, ANOD = "#257de0", "#f47230"
INK, INK2, GRID, BAND = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#d9d9d9"
STYLES = ["-", (0, (5, 2)), (0, (1, 1.5))]


def crop_monotone(th, x_b):
    """Keep the contiguous stretch around x_b where Gamma > 0, so Phi(x) is invertible (a wide table has flagged
    points near liquid miscibility gaps at its ends)."""
    bad = np.where(~(th.gam > 0))[0]
    kb = int(np.searchsorted(th.x, x_b))
    lo = bad[bad < kb].max() + 1 if np.any(bad < kb) else 0
    hi = bad[bad > kb].min() if np.any(bad > kb) else len(th.x)
    th.x, th.gam, th.d = th.x[lo:hi], th.gam[lo:hi], th.d[lo:hi]
    th.phi = th._cum(th.d)
    th.e = th._cum(th.d / th.x)  # int Phi'/x dx, for eta
    return th


def style_axes(ax):
    ax.grid(True, color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True, help="activity table with every --T-C (and its edge arrays)")
    ap.add_argument("--T-C", type=float, nargs="+", required=True, help="temperatures to compare (first = main)")
    ap.add_argument("--fit", required=True, help="fit_elt_dshape.py CSV (constant D; fast term optional)")
    ap.add_argument("--curves", help="its _curves.npz, for the measured eta0 per pulse (default: next to --fit)")
    ap.add_argument("--first-fit", help="pulse-1 fit CSV with t_al (else --t-al)")
    ap.add_argument("--t-al", type=float, default=0.28)
    ap.add_argument("--x-b", type=float, required=True)
    ap.add_argument("--c-T", type=float, required=True, help="mol/m^3")
    ap.add_argument("--i-lim", help="dissolution-clock i_lim values, A/cm2, comma-separated")
    ap.add_argument("--D-lit", help="literature D range 'lo,hi' (m2/s), drawn as a band; omit for none")
    ap.add_argument("--target", type=float, default=0.5, help="target current density, A/cm2")
    ap.add_argument("--i-top", type=float, default=0.6, help="current axis limit, A/cm2")
    ap.add_argument("--out", required=True, help="output stem")
    a = ap.parse_args(argv)

    P = pd.read_csv(a.fit)
    if "holdout" in P:
        P = P[P["holdout"] != True]  # noqa: E712
    if int(P["n_beta"].iloc[0]) if "n_beta" in P else 0:
        raise SystemExit("this script assumes constant D (an --n-beta 0 fit)")
    D0 = float(P["D_Al0"].iloc[0])
    dc = float(P["delta_c_eff_m"].mean() if "delta_c_eff_m" in P else P["delta_c_m"].mean())
    da = float(P["delta_a_eff_m"].mean() if "delta_a_eff_m" in P else P["delta_a_m"].mean())
    R_f = float(P["R_f_V_per_Acm2"].iloc[0]) if "R_f_V_per_Acm2" in P and np.isfinite(P["R_f_V_per_Acm2"].iloc[0]) \
        else 0.0
    t_al = float(pd.read_csv(a.first_fit).set_index("pulse").loc[1, "t_al"]) if a.first_fit else a.t_al
    K = a.c_T * D0 / dc
    print(f"fit {os.path.basename(a.fit)}: D_Al,0 {D0:.3g} m2/s, delta_c {1e6 * dc:.0f} um, delta_a {1e6 * da:.0f} um, "
          f"K_c = c_T D/delta_c {K:.3g} mol/m2/s, R_f {1e3 * R_f:.0f} mV per A/cm2, t_Al {t_al:.3f}")

    i = np.linspace(0.0, a.i_top, 601)  # A/cm2
    iS = 1e4 * i
    res, rows = {}, []
    for T in a.T_C:
        th = crop_monotone(Thermo(a.table, T), a.x_b)
        ed = edges_at(a.table, T)
        x_lo, x_hi = ed.get("low", np.nan), ed.get("high", np.nan)
        pb = th.Phi(a.x_b)
        dPc, dPa = pb - th.Phi(x_lo), th.Phi(x_hi) - pb
        ilc, ila = 3 * F * K * dPc / 1e4, 3 * F * a.c_T * D0 / da * dPa / 1e4
        x_c = th.x_of_Phi(pb - iS * dc / (3 * F * a.c_T * D0))
        x_a = th.x_of_Phi(pb + iS * da / (3 * F * a.c_T * D0))
        x_c[i > ilc], x_a[i > ila] = np.nan, np.nan  # past the edge the surface is pinned by a film
        pre = RG * (T + 273.15) / (3 * F) * (1 - t_al)
        E = lambda x: np.interp(x, th.x, th.e, left=np.nan, right=np.nan)  # noqa: E731
        Vc = pre * ((E(x_a) - E(a.x_b)) - (E(x_c) - E(a.x_b)))
        res[T] = dict(x_lo=x_lo, x_hi=x_hi, ilc=ilc, ila=ila, x_c=x_c, x_a=x_a, V=Vc, dPc=dPc)
        D_need = D0 * a.target / ilc
        rows.append(dict(T_C=T, x_lo=x_lo, x_hi=x_hi, Gamma_lo=th.Gamma(x_lo), Gamma_b=th.Gamma(a.x_b),
                         Gamma_hi=th.Gamma(x_hi), dPhi_c=dPc, dPhi_a=dPa, i_lim_c=ilc, i_lim_a=ila,
                         D_for_target_fixed_delta=D_need, D_for_target_fixed_tau=D0 * (a.target / ilc) ** 2,
                         delta_c_for_target_fixed_D=dc * ilc / a.target))
    S = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\nper temperature (i in A/cm2; D in m2/s; delta in m). 'fixed tau' keeps delta^2/D at the fitted value:")
    print(S.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    S.to_csv(a.out + "_summary.csv", index=False, float_format="%.6g")
    pd.DataFrame({"i_A_cm2": i, **{f"{k}_{T:g}": res[T][k] for T in a.T_C for k in ("x_c", "x_a", "V")}}).to_csv(
        a.out + "_current.csv", index=False, float_format="%.6g")

    meas = []
    cpath = a.curves or a.fit.replace(".csv", "_curves.npz")
    if os.path.exists(cpath):
        C = np.load(cpath)
        for k in sorted(int(n[1:-5]) for n in C.files if n.endswith("_info")):
            info = C[f"p{k}_info"]
            meas.append((k, float(info[0]), abs(float(info[5]))))
    il = [float(v) for v in a.i_lim.split(",")] if a.i_lim else []

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors

    # ------------------------------------------------------------------------- figure 1: current density sweep
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    for j, T in enumerate(a.T_C):
        r, ls = res[T], STYLES[j % 3]
        ax[0].plot(i, r["x_c"], color=CATH, ls=ls, lw=2, label=f"cathode surface, {T:g} °C")
        ax[0].plot(i, r["x_a"], color=ANOD, ls=ls, lw=2, label=f"anode surface, {T:g} °C")
        for xe in (r["x_lo"], r["x_hi"]):
            ax[0].axhline(xe, color=INK2, ls=ls, lw=1)
        ax[0].plot([r["ilc"]], [r["x_lo"]], "o", color=CATH, ms=7, mec="white", mew=1.5)
        ax[0].plot([r["ila"]], [r["x_hi"]], "o", color=ANOD, ms=7, mec="white", mew=1.5)
        ax[1].plot(i, 1e3 * r["V"], color=INK, ls=ls, lw=2, label=f"concentration voltage, {T:g} °C")
        if j == 0 and R_f:
            ax[1].plot(i, 1e3 * (r["V"] + R_f * i), color=CATH, ls=ls, lw=1.5,
                       label=f"+ fast term R_f·i ({1e3 * R_f:.0f} mV per A/cm²)")
        for axx in ax:
            axx.axvline(r["ilc"], color=CATH, ls=ls, lw=1)
    r0 = res[a.T_C[0]]
    ax[0].text(a.i_top * 0.98, r0["x_hi"], f"anode edge {r0['x_hi']:.3f}", ha="right", va="bottom", color=INK2,
               fontsize=8)
    ax[0].text(a.i_top * 0.98, r0["x_lo"], f"cathode edge {r0['x_lo']:.3f}", ha="right", va="top", color=INK2,
               fontsize=8)
    if meas:
        mi, mv = np.array([m[1] for m in meas]), np.array([m[2] for m in meas])
        ax[1].plot(mi, 1e3 * mv, "o", color=INK, ms=6, mfc="white", mew=1.5, label="measured η at interrupt (fit pulses)")
        for k, x, y in meas:
            ax[1].annotate(str(k), (x, 1e3 * y), xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK2)
    for axx in ax:
        if il:
            axx.axvspan(min(il), max(il), color=BAND, alpha=0.6, lw=0, label="dissolution clock i_lim")
        axx.axvline(a.target, color=INK2, ls=(0, (1, 2)), lw=1.2, label=f"target {a.target:g} A/cm²")
        axx.set_xlim(0, a.i_top)
        axx.set_xlabel("current density (A/cm²)", color=INK)
        style_axes(axx)
    ax[0].set_ylabel("x(AlF₃) at the surface", color=INK)
    ax[1].set_ylabel("mV", color=INK)
    ax[0].set_title("Steady surface compositions (dots: liquidus reached)", loc="left", fontsize=11, color=INK)
    ax[1].set_title("Steady overpotential vs current density", loc="left", fontsize=11, color=INK)
    ax[0].legend(fontsize=8, frameon=False, loc="center right")
    ax[1].legend(fontsize=8, frameon=False, loc="upper left")
    fig.savefig(a.out + "_current.png", dpi=150)

    # ------------------------------------------------------------------------- figure 2: diffusivity sweep
    T0 = a.T_C[0]
    dP = res[T0]["dPc"]
    Dg = np.logspace(-12, -8, 300)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    i_fd = 3 * F * a.c_T * Dg / dc * dP / 1e4  # hold delta_c
    i_ft = 3 * F * a.c_T * Dg / (dc * np.sqrt(Dg / D0)) * dP / 1e4  # hold delta^2/D
    ax[0].plot(Dg, i_fd, color=CATH, lw=2, label=f"δ_c held at {1e6 * dc:.0f} µm (amplitude then wrong)")
    ax[0].plot(Dg, i_ft, color=CATH, lw=2, ls=(0, (5, 2)), label="relaxation time δ²/D held (amplitude then wrong)")
    ax[0].plot([D0], [res[T0]["ilc"]], "o", color=INK, ms=8, mec="white", mew=1.5,
               label=f"fit: D {D0:.2g} m²/s, i_lim {res[T0]['ilc']:.3f} A/cm²")
    ax[0].axhline(a.target, color=INK2, ls=(0, (1, 2)), lw=1.2, label=f"target {a.target:g} A/cm²")
    if il:
        ax[0].axhspan(min(il), max(il), color=BAND, alpha=0.6, lw=0, label="dissolution clock i_lim")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_ylim(1e-2, 1e2)
    ax[0].set_xlabel("D_Al,0 (m²/s)", color=INK)
    ax[0].set_ylabel("cathode i_lim (A/cm²)", color=INK)
    ax[0].set_title(f"Cathode limiting current vs diffusivity, {T0:g} °C", loc="left", fontsize=11, color=INK)

    dg = np.logspace(-5, -2, 300)
    DD, dd = np.meshgrid(Dg, dg)
    IM = 3 * F * a.c_T * DD / dd * dP / 1e4
    lev = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]
    pc = ax[1].pcolormesh(DD, 1e6 * dd, IM, shading="auto", cmap="Blues",
                          norm=colors.LogNorm(vmin=1e-3, vmax=1e2), rasterized=True)
    cs = ax[1].contour(DD, 1e6 * dd, IM, levels=lev, colors=INK2, linewidths=0.8)
    ax[1].clabel(cs, fmt=lambda v: f"{v:g}", fontsize=8)
    ax[1].contour(DD, 1e6 * dd, IM, levels=[a.target], colors=INK, linewidths=1.8)
    ax[1].plot(Dg, 1e6 * dc * Dg / D0, color=ANOD, lw=2, label="amplitude fixed (δ/D = fit)")
    ax[1].plot(Dg, 1e6 * dc * np.sqrt(Dg / D0), color=ANOD, lw=2, ls=(0, (5, 2)), label="relaxation time fixed (δ²/D = fit)")
    ax[1].plot([D0], [1e6 * dc], "o", color=INK, ms=8, mec="white", mew=1.5, label="fit")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_ylim(1e6 * dg[0], 1e6 * dg[-1])
    ax[1].set_xlabel("D_Al,0 (m²/s)", color=INK)
    ax[1].set_ylabel("δ_c (µm)", color=INK)
    ax[1].set_title(f"Cathode i_lim (A/cm²) over D and δ; bold: {a.target:g}", loc="left", fontsize=11, color=INK)
    fig.colorbar(pc, ax=ax[1], label="i_lim (A/cm²)")
    if a.D_lit:
        lo, hi = (float(v) for v in a.D_lit.split(","))
        for axx in ax:
            axx.axvspan(lo, hi, color="#00b894", alpha=0.18, lw=0, label="literature D")
    for axx in ax:
        style_axes(axx)
        axx.legend(fontsize=8, frameon=False, loc="upper left")
    fig.savefig(a.out + "_diffusivity.png", dpi=150)
    print(f"\nwrote {a.out}_current.png, {a.out}_diffusivity.png, {a.out}_summary.csv, {a.out}_current.csv")


if __name__ == "__main__":
    main()
