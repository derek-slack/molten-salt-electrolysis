"""Per-interrupt time series for one ELT run: voltages, overpotentials, R_Omega, K and surface compositions.

For every pulse in a trimmed interrupt file (trim_interrupts.py output: pulse, status, t_star, t_rel, V, I) it
reports, against run time:
  measured   i, V_on, eta_tot (sqrt-t intercept, method note 6 / procedure note 4.1), R_Omega = (V_on - eta_tot)/I,
             the voltage left at the end of the rest, and the drift of the hold voltage over its last 5 min
  procedure  (procedure note 4.4-4.5, numpy only, no transient solver)
             K_1 from the first pulse, symmetric (eq. 10), solved by bisection, unless --K-a is given;
             then for each pulse: x_a from K_a, eta_a, eta_c = eta_tot - eta_a, x_c by inverting eta_c, and
             K_c,j = i_j / (3F [Phi(x_b) - Phi(x_c)])
  checks     x_a and x_c against the liquid window at T (from the table's edges); a pulse whose anode or cathode
             falls outside the activity table gets no K_c (flag 'outside table'), and one past the window edges
             is flagged 'past liquidus' (the model's surface would be supersaturated: deposition regime)

Optionally overlays the transient-fit K and delta of the early pulses (--fits, a _joint.csv from fit_elt_joint.py).

Usage (from the repository root, pycalphad or JAX python; needs numpy, pandas, matplotlib):
  $PY saltdb/electrochem/elt_timeseries.py "runs/RUN-A/..._interrupts.csv.gz" \
      --table logs/act_table.npz --T-C 655 --x-b 0.44 --t-al 0.02 --area 30e-4 \
      --fits "runs/RUN-A/..._interrupts_joint.csv" --name RUN-A
Writes <input>_timeseries.csv and <input>_timeseries.png.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

F, RG = 96485.33212, 8.314462618


# --------------------------------------------------------------------------------------------- thermodynamics
class Thermo:
    """Phi(x) and G(x) = int Phi'(x)/x dx on a fine grid from the activity table (Gamma linear between points,
    as in electrolysis_interrupt.JaxThermo). Everything is monotone increasing in x, so inverses are interpolation."""

    def __init__(self, path, T_C, draw=0, refine=20):
        Z = np.load(path, allow_pickle=True)
        Ts = np.asarray(Z["T_C"], float)
        k = int(np.argmin(np.abs(Ts - T_C)))
        if abs(Ts[k] - T_C) > 1e-6:
            raise SystemExit(f"table has no temperature {T_C} C (has {list(Ts)})")
        x, g = np.asarray(Z["x"], float), np.asarray(Z["gamma"], float)[draw, k]
        self.x = np.linspace(x[0], x[-1], (len(x) - 1) * refine + 1)
        gam = np.interp(self.x, x, g)
        dphi = gam * (1 + 2 * self.x) / (1 - self.x)
        cum = lambda f: np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(self.x))])
        self.phi, self.G = cum(dphi), cum(dphi / self.x)
        self.lo, self.hi = float(self.x[0]), float(self.x[-1])
        self.edges = {}
        if "edge_T_C" in Z.files:
            for tc, side, xe in zip(Z["edge_T_C"], Z["edge_side"], Z["edge_x"]):
                if abs(float(tc) - T_C) < 1e-6:
                    self.edges[str(side)] = float(xe)

    def Phi(self, x):
        return np.interp(x, self.x, self.phi, left=np.nan, right=np.nan)

    def x_of_Phi(self, p):
        return np.interp(p, self.phi, self.x, left=np.nan, right=np.nan)

    def Gx(self, x):
        return np.interp(x, self.x, self.G, left=np.nan, right=np.nan)

    def x_of_G(self, g):
        return np.interp(g, self.G, self.x, left=np.nan, right=np.nan)


# ------------------------------------------------------------------------------------------------ per pulse
def measure(g, sqrt_lo, sqrt_hi, end_s=5.0, drift_s=300.0):
    g = g.sort_values("t_rel")
    on = g[(g.t_rel >= -2.0) & (g.t_rel <= -0.05)]
    on = on[on.I > 0.9 * on.I.median()]
    V_on, I_on = float(on.V.mean()), float(on.I.mean())
    s = g[(g.t_rel >= sqrt_lo) & (g.t_rel <= sqrt_hi)]
    slope, eta0 = np.polyfit(np.sqrt(s.t_rel.values), s.V.values, 1)
    post = g[g.t_rel > 0]
    back = post[post.I.abs() > 0.5]
    t_stop = float(back.t_rel.min()) - 0.1 if len(back) else float(post.t_rel.max())
    rest = post[post.t_rel <= t_stop]
    V_end = float(rest[rest.t_rel >= t_stop - end_s].V.mean())
    hold = g[(g.t_rel < -0.1) & (g.t_rel >= -drift_s) & (g.I > 0.9 * I_on)]
    drift = float(np.polyfit(hold.t_rel.values, hold.V.values, 1)[0] * 60e3) if len(hold) > 1000 else np.nan
    return dict(I_on=I_on, V_on=V_on, eta_tot=float(eta0), R_ohm=(V_on - eta0) / I_on, rest_s=t_stop,
                V_end_rest=V_end, hold_drift_mV_min=drift, status=str(g.status.iloc[0]), t_star_s=float(g.t_star.iloc[0]))


def surfaces(th, x_b, i, K, c):
    """Steady surface compositions and overpotentials at current density i for transport K (both electrodes)."""
    dphi = i / (3 * F * K)
    pb, gb = th.Phi(x_b), th.Gx(x_b)
    x_c, x_a = th.x_of_Phi(pb - dphi), th.x_of_Phi(pb + dphi)
    return x_c, x_a, c * (gb - th.Gx(x_c)), c * (th.Gx(x_a) - gb)


def solve_K1(th, x_b, i, eta_tot, c, lo=1e-6, hi=1.0, n=200):
    """Eq. 10: symmetric K with eta_c + eta_a = eta_tot; bisection in log K (eta decreases as K rises)."""
    def f(K):
        _, _, ec, ea = surfaces(th, x_b, i, K, c)
        return ec + ea - eta_tot
    a, b = np.log(lo), np.log(hi)
    fa = f(np.exp(a))
    if not np.isfinite(fa):  # smallest K drives a surface out of the table: move the bracket up until finite
        for a in np.linspace(np.log(lo), np.log(hi), 400):
            fa = f(np.exp(a))
            if np.isfinite(fa):
                break
    if not (np.isfinite(fa) and fa > 0 > f(np.exp(b))):
        return np.nan
    for _ in range(n):
        m = 0.5 * (a + b)
        if f(np.exp(m)) > 0:
            a = m
        else:
            b = m
    return float(np.exp(0.5 * (a + b)))


# --------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--table", required=True)
    ap.add_argument("--T-C", type=float, required=True)
    ap.add_argument("--x-b", type=float, required=True)
    ap.add_argument("--t-al", type=float, required=True)
    ap.add_argument("--area", type=float, required=True, help="m^2")
    ap.add_argument("--K-a", type=float, help="anode K (mol/m2/s); default: K_1 from the first pulse (eq. 10)")
    ap.add_argument("--first", type=int, default=1, help="pulse used for K_1")
    ap.add_argument("--sqrt-window", default="0.1,0.5")
    ap.add_argument("--fits", help="_joint.csv from fit_elt_joint.py, to overlay transient-fit K and delta")
    ap.add_argument("--name", default="")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)

    th = Thermo(a.table, a.T_C)
    x_lo, x_hi = th.edges.get("low", np.nan), th.edges.get("high", np.nan)
    c = RG * (a.T_C + 273.15) * (1 - a.t_al) / (3 * F)
    lo_s, hi_s = (float(v) for v in a.sqrt_window.split(","))

    d = pd.read_csv(a.file)
    rows = []
    for k, g in d.groupby("pulse"):
        r = dict(pulse=int(k), **measure(g, lo_s, hi_s))
        r["i_A_cm2"] = r["I_on"] / a.area / 1e4
        rows.append(r)
    T = pd.DataFrame(rows).sort_values("pulse").reset_index(drop=True)
    t0 = float(T.t_star_s.min())

    p1 = T[T.pulse == a.first].iloc[0]
    K1 = solve_K1(th, a.x_b, p1.I_on / a.area, p1.eta_tot, c)
    K_a = a.K_a if a.K_a else K1
    pb = th.Phi(a.x_b)
    i_max_c = 3 * F * K_a * (pb - th.Phi(x_lo)) if np.isfinite(x_lo) else np.nan
    i_max_a = 3 * F * K_a * (th.Phi(x_hi) - pb) if np.isfinite(x_hi) else np.nan
    print(f"table x {th.lo:.3f}-{th.hi:.3f}; liquid window at {a.T_C:g} C: {x_lo:.4f}-{x_hi:.4f}")
    print(f"K_1 (eq. 10, pulse {a.first}, sqrt-t eta_tot) = {K1:.4g} mol/m2/s;  K_a used = {K_a:.4g}")
    print(f"i_max with K = K_a: cathode {i_max_c / 1e4:.4f} A/cm2, anode {i_max_a / 1e4:.4f} A/cm2")

    out = []
    for _, r in T.iterrows():
        i = r.I_on / a.area
        _, x_a, _, eta_a = surfaces(th, a.x_b, i, K_a, c)
        eta_c = r.eta_tot - eta_a
        x_c = th.x_of_G(th.Gx(a.x_b) - eta_c / c) if np.isfinite(eta_a) else np.nan
        K_c = i / (3 * F * (pb - th.Phi(x_c))) if np.isfinite(x_c) and x_c < a.x_b else np.nan
        flags = []
        if not np.isfinite(x_a):
            flags.append("anode outside table")
        elif x_a > x_hi:
            flags.append("anode past liquidus")
        if np.isfinite(eta_a) and not np.isfinite(x_c):
            flags.append("cathode outside table")
        elif np.isfinite(x_c) and x_c < x_lo:
            flags.append("cathode past liquidus")
        out.append(dict(r.to_dict(), t_h=(r.t_star_s - t0) / 3600.0, eta_a=eta_a, eta_c=eta_c if np.isfinite(eta_a)
                        else np.nan, x_a=x_a, x_c=x_c, K_c=K_c, K_a=K_a, flags="; ".join(flags)))
    S = pd.DataFrame(out)

    cols = ["pulse", "t_h", "i_A_cm2", "V_on", "eta_tot", "R_ohm", "V_end_rest", "hold_drift_mV_min",
            "eta_a", "eta_c", "x_a", "x_c", "K_c", "flags"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(S[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    stem = os.path.splitext(os.path.splitext(a.file)[0])[0]
    S.to_csv(stem + "_timeseries.csv", index=False, float_format="%.6g")
    print(f"wrote {stem}_timeseries.csv")
    if a.no_plot:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    C1, C2, C3 = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(6, 1, figsize=(9, 13), sharex=True)
    t = S.t_h.values

    def style(axis, ylabel):
        axis.set_ylabel(ylabel)
        axis.grid(True, color=GRID, lw=0.6)
        axis.set_axisbelow(True)

    def series(axis, y, color, label, marker="o"):
        axis.plot(t, y, "-", color=color, lw=2, marker=marker, ms=6, mec="white", mew=1.5, label=label)

    series(ax[0], S.i_A_cm2, C1, "current density")
    ax[0].axhline(i_max_c / 1e4, color=INK2, ls="--", lw=1)
    ax[0].text(t[-1], i_max_c / 1e4, f" i_max {i_max_c / 1e4:.3f}", va="bottom", ha="right", color=INK2, fontsize=8)
    style(ax[0], "i (A/cm²)")

    series(ax[1], S.V_on, C1, "V_on")
    series(ax[1], S.eta_tot, C2, "η_tot at interrupt (√t)", "s")
    series(ax[1], S.V_end_rest, C3, "V at end of rest", "^")
    style(ax[1], "voltage (V)")
    ax[1].legend(frameon=False, fontsize=8, loc="upper left")

    series(ax[2], S.R_ohm, C1, "R_Ω")
    style(ax[2], "R_Ω (Ω)")

    series(ax[3], S.eta_c, C1, "η_c = η_tot − η_a")
    series(ax[3], S.eta_a, C2, "η_a (K_a fixed)", "s")
    style(ax[3], "overpotential (V)")
    ax[3].legend(frameon=False, fontsize=8, loc="upper left")

    series(ax[4], S.K_c, C1, "K_c (procedure 4.5)")
    ax[4].axhline(K_a, color=INK2, ls="--", lw=1)
    ax[4].text(t[0], K_a, " K_a", va="bottom", color=INK2, fontsize=8)
    if a.fits and os.path.exists(a.fits):
        Fj = pd.read_csv(a.fits)
        kcol = "K_c" if "K_c" in Fj.columns else "K_mol_m2_s"
        tt = S.set_index("pulse").loc[Fj.pulse, "t_h"].values
        ax[4].plot(tt, Fj[kcol], "s", color=C2, ms=6, mec="white", mew=1.5, label="K (transient fit)")
    style(ax[4], "K (mol m⁻² s⁻¹)")
    ax[4].legend(frameon=False, fontsize=8, loc="upper left")

    ax[5].axhspan(x_lo, x_hi, color=GRID, lw=0)
    ax[5].text(t[0], x_hi, " liquid window", va="top", color=INK2, fontsize=8)
    series(ax[5], S.x_c, C1, "x_c (cathode surface)")
    series(ax[5], S.x_a, C2, "x_a (anode surface)", "s")
    ax[5].axhline(a.x_b, color=INK2, lw=0.8)
    style(ax[5], "x (AlF₃)")
    ax[5].legend(frameon=False, fontsize=8, loc="lower left")
    ax[5].set_xlabel("time since first interrupt (h)")

    if S.K_c.isna().any():
        ax[5].text(0.99, 0.02, "pulses with no point: surface outside the activity table", transform=ax[5].transAxes,
                   ha="right", va="bottom", color=INK2, fontsize=7)
    fig.suptitle(f"{a.name} per-interrupt parameters ({a.T_C:g} °C, t_Al {a.t_al:g}, A {a.area * 1e4:g} cm²)",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(stem + "_timeseries.png", dpi=170)
    print(f"wrote {stem}_timeseries.png")


if __name__ == "__main__":
    main()
