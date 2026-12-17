"""Salt-film checks for an ELT run: is the cathode surface past the liquidus, and do the relaxations show a film?

Check 1 (liquidus). The liquid window at T from the activity table's edges (edge_T_C, edge_side, edge_x) against
the surface compositions of the constant-D fit (fit_elt_dshape.py --n-beta 0). For every pulse, including those
above onset that were not fitted, the steady surface compositions are predicted from that fit's D_Al,0 and mean
delta (Phi linear across the layer, as in Cell.steady):
    Phi(x_c) = Phi(x_b) - i delta / (3F c_T D_Al,0),   Phi(x_a) = Phi(x_b) + i delta / (3F c_T D_Al,0)
and the current at which each surface reaches its liquidus edge is reported.

Check 2 (film signature). A film that dissolves after the interrupt holds the surface at the liquidus while it
lasts, so the early relaxation is flatter (a shelf) and the decay is delayed. Diffusion alone gives a smooth decay
whose rate peak, in -dV/dln t, does not move with current. The figure shows, per pulse, V(t) - V(end of rest) and
-dV/dln t on a log time axis, coloured by current, and the constant-D model's residuals for the fitted pulses
(where in time the misfit sits). The table gives the time of the rate peak and the early slope per pulse.

No JAX, runs in seconds. Usage (from the repository root):
  python mselec/diagnostics/film_checks.py "runs/RUN-A/run_a_interrupts.csv.gz" \
      --fit "runs/RUN-A/run_a_interrupts_dshape_n0_par.csv" \
      --table logs/act_table.npz --T-C 655 --x-b 0.44 --c-T 3.0e4 --area 30e-4
Add --edges-table logs/<uncropped table>.npz if the cropped table has no edge arrays.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

F = 96485.33212


class Thermo:
    """Phi(x) = int Gamma (1+2x)/(1-x) dx on a fine grid (as JaxThermo, numpy)."""

    def __init__(self, path, T_C, refine=20):
        Z = np.load(path, allow_pickle=True)
        Ts = np.asarray(Z["T_C"], float)
        k = int(np.argmin(np.abs(Ts - T_C)))
        if abs(Ts[k] - T_C) > 1e-6:
            raise SystemExit(f"table has no temperature {T_C} C (has {list(Ts)})")
        x, g = np.asarray(Z["x"], float), np.asarray(Z["gamma"], float)[0, k]
        self.x = np.linspace(x[0], x[-1], (len(x) - 1) * refine + 1)
        self.gam = np.interp(self.x, x, g)
        self.d = self.gam * (1 + 2 * self.x) / (1 - self.x)
        self.phi = self._cum(self.d)

    def _cum(self, f):
        return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(self.x))])

    def use_dx(self, xs, g):
        """D(x)/D_Al,0 tabulated at xs (from a fit's _Dx.csv): 'Phi' becomes Psi = int g dPhi, in which the steady
        layer is linear. g is interpolated in log, constant outside xs (as the clipped GP)."""
        gf = np.exp(np.interp(self.x, xs, np.log(g)))
        self.phi = self._cum(gf * self.d)

    def Phi(self, x):
        return np.interp(x, self.x, self.phi, left=np.nan, right=np.nan)

    def x_of_Phi(self, p):
        return np.interp(p, self.phi, self.x, left=np.nan, right=np.nan)

    def Gamma(self, x):
        return np.interp(x, self.x, self.gam, left=np.nan, right=np.nan)


def edges_at(path, T_C):
    Z = np.load(path, allow_pickle=True)
    if "edge_T_C" not in Z.files:
        return {}
    return {str(s): float(x) for tc, s, x in zip(Z["edge_T_C"], Z["edge_side"], Z["edge_x"])
            if abs(float(tc) - T_C) < 1e-6}


def relaxation(g, area, t0=0.03):
    """Rest after the interrupt: t, V (raw 20 ms samples), i_on (A/m^2), V at the end of the rest."""
    g = g.sort_values("t_rel")
    on = g[(g.t_rel >= -2.0) & (g.t_rel <= -0.05)]
    on = on[on.I > 0.9 * on.I.median()]
    post = g[g.t_rel > 0]
    back = post[post.I.abs() > 0.5]
    t_stop = float(back.t_rel.min()) - 0.1 if len(back) else float(post.t_rel.max())
    r = post[(post.t_rel >= t0) & (post.t_rel <= t_stop)]
    V_end = float(r[r.t_rel >= t_stop - 5.0].V.mean())
    return r.t_rel.values, r.V.values, float(on.I.mean()) / area, V_end


def log_binned(t, V, per_decade=12):
    """Mean V in log-spaced time bins (empty bins dropped)."""
    edges = 10 ** np.arange(np.floor(np.log10(t.min()) * per_decade) / per_decade,
                            np.log10(t.max()) + 1.0 / per_decade, 1.0 / per_decade)
    idx = np.digitize(t, edges)
    tb, Vb = [], []
    for k in np.unique(idx):
        m = idx == k
        if m.sum() >= 1:
            tb.append(np.exp(np.mean(np.log(t[m]))))
            Vb.append(V[m].mean())
    return np.asarray(tb), np.asarray(Vb)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="<run>_interrupts.csv.gz")
    ap.add_argument("--fit", required=True, help="CSV of the constant-D fit (fit_elt_dshape.py --n-beta 0)")
    ap.add_argument("--curves", help="its _curves.npz (default: next to --fit)")
    ap.add_argument("--table", required=True)
    ap.add_argument("--edges-table", help="table with the liquid-window edges, if --table has none")
    ap.add_argument("--T-C", type=float, required=True)
    ap.add_argument("--x-b", type=float, required=True)
    ap.add_argument("--c-T", type=float, required=True, help="mol/m^3")
    ap.add_argument("--area", type=float, required=True, help="m^2")
    ap.add_argument("--out", help="figure path (default: <file stem>_film_checks.png)")
    a = ap.parse_args(argv)

    th = Thermo(a.table, a.T_C)
    ed = edges_at(a.edges_table or a.table, a.T_C)
    x_lo, x_hi = ed.get("low", np.nan), ed.get("high", np.nan)
    P = pd.read_csv(a.fit)
    if "holdout" in P:
        P = P[P["holdout"] != True]  # noqa: E712
    D0 = float(P["D_Al0"].iloc[0])
    nb = int(P["n_beta"].iloc[0]) if "n_beta" in P else 0
    if nb:
        dx_path = a.fit.replace(".csv", "_Dx.csv")
        Dx = pd.read_csv(dx_path)
        th.use_dx(Dx["x"].values, Dx["D_Al"].values / D0)
        print(f"D(x) from {dx_path} ({nb} FoKL terms): limits and surfaces use Psi = int (D/D_Al,0) dPhi")
    pb = th.Phi(a.x_b)
    dbar = float(P["delta_c_m"].mean())  # cathode layer (= anode layer in a symmetric fit)
    dbar_a = float(P["delta_a_m"].mean()) if "delta_a_m" in P else dbar
    if "delta_c_eff_m" in P:  # porous-layer fit: steady transport uses delta + L_p (1/f_p - 1)
        dbar, dbar_a = float(P["delta_c_eff_m"].mean()), float(P["delta_a_eff_m"].mean())
    fitted = P.set_index("pulse")

    print(f"table x {th.x[0]:.4f}-{th.x[-1]:.4f}; liquid window at {a.T_C:g} C: "
          f"x_lo {x_lo:.4f} (cathode side), x_hi {x_hi:.4f} (anode side)"
          + ("" if ed else "   [no edges in the table: pass --edges-table]"))
    print(f"Gamma at the edges: {th.Gamma(x_lo):.3g} (low), {th.Gamma(x_hi):.3g} (high); at x_b {th.Gamma(a.x_b):.3g}")
    i_c = 3 * F * a.c_T * D0 / dbar * (pb - th.Phi(x_lo)) / 1e4  # A/cm2
    i_a = 3 * F * a.c_T * D0 / dbar_a * (th.Phi(x_hi) - pb) / 1e4
    print(f"fit: D_Al,0 {D0:.4g} m2/s, mean delta_c {1e6 * dbar:.1f} um, delta_a {1e6 * dbar_a:.1f} um "
          f"-> surface reaches the liquidus at "
          f"i = {i_c:.4f} A/cm2 (cathode), {i_a:.4f} A/cm2 (anode)\n")

    d = pd.read_csv(a.file)
    rows, curves = [], {}
    for k in sorted(d.pulse.unique()):
        t, V, i_on, V_end = relaxation(d[d.pulse == k], a.area)
        if len(t) < 50 or not np.isfinite(i_on) or i_on <= 0:
            continue
        x_c = th.x_of_Phi(pb - i_on * dbar / (3 * F * a.c_T * D0))
        x_a = th.x_of_Phi(pb + i_on * dbar_a / (3 * F * a.c_T * D0))
        tb, Vb = log_binned(t, V - V_end)
        rate = -np.gradient(Vb, np.log(tb))
        ok = tb < 0.5 * tb.max()  # the rate peak before the tail of the rest
        t_peak = float(tb[ok][np.argmax(rate[ok])]) if ok.sum() > 3 else np.nan
        early = (tb >= 0.03) & (tb <= 0.3)
        s_early = float(-np.polyfit(np.log(tb[early]), Vb[early], 1)[0]) if early.sum() >= 3 else np.nan
        status = "fitted" if k in fitted.index else "not fitted"
        flag = []
        if np.isnan(x_c) or x_c < x_lo:
            flag.append("cathode past liquidus" if not np.isnan(x_c) else "cathode beyond table")
        if np.isnan(x_a) or x_a > x_hi:
            flag.append("anode past liquidus" if not np.isnan(x_a) else "anode beyond table")
        rows.append(dict(pulse=k, i_A_cm2=i_on / 1e4, x_c=x_c, x_a=x_a,
                         x_c_fit=fitted.loc[k, "x_c"] if k in fitted.index else np.nan,
                         frac_c=(pb - th.Phi(x_c)) / (pb - th.Phi(x_lo)) if np.isfinite(x_c) else np.nan,
                         frac_a=(th.Phi(x_a) - pb) / (th.Phi(x_hi) - pb) if np.isfinite(x_a) else np.nan,
                         eta_rest_mV=1e3 * float(Vb[0]), early_slope_mV=1e3 * s_early, t_peak_s=t_peak,
                         status=status, flags="; ".join(flag)))
        curves[k] = (tb, Vb, rate, i_on / 1e4)

    T = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("per pulse: x_c, x_a predicted from the fit (steady layers); frac_c = share of the cathode Phi-window used "
          "(1 = at the liquidus); eta_rest = V - V_end at 30 ms; early slope = -dV/dln t over 0.03-0.3 s; t_peak = "
          "time of the largest -dV/dln t")
    print(T.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # ------------------------------------------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors

    INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    imax = max(c[3] for c in curves.values())
    norm = colors.Normalize(vmin=0.0, vmax=imax)
    cmap = colors.LinearSegmentedColormap.from_list("seq", [cm.Blues(0.35), cm.Blues(0.95)])
    curves_path = a.curves or a.fit.replace(".csv", "_curves.npz")
    C = np.load(curves_path) if os.path.exists(curves_path) else None

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    for k, (tb, Vb, rate, i) in curves.items():
        col = cmap(norm(i))
        lw = 2.0 if k in fitted.index else 1.4
        ls = "-" if k in fitted.index else (0, (4, 2))
        ax[0].plot(tb, 1e3 * Vb, color=col, lw=lw, ls=ls, label=f"{k}: {i:.3f}")
        ax[1].plot(tb, 1e3 * rate, color=col, lw=lw, ls=ls)
    if C is not None:
        for k in fitted.index:
            if f"p{k}_t" in C.files:
                i = float(fitted.loc[k, "i_A_cm2"])
                ax[2].plot(C[f"p{k}_t"], 1e3 * (C[f"p{k}_model"] - C[f"p{k}_V"]), color=cmap(norm(i)), lw=1.6,
                           label=f"{k}: {i:.3f}")
        ax[2].axhline(0, color=INK2, lw=1)
        ax[2].legend(title="pulse: i (A/cm²)", fontsize=8, title_fontsize=8, frameon=False)
    else:
        ax[2].text(0.5, 0.5, "no curves file", ha="center", transform=ax[2].transAxes, color=INK2)
    fit_lbl = (f"D(x), {nb} FoKL terms" if nb else "constant D") + (", asymmetric" if "delta_a_m" in P and
                                                                      not np.allclose(P["delta_a_m"], P["delta_c_m"]) else "")
    titles = ["V − V(end of rest)", "−dV / d ln t  (relaxation rate)", f"model − data ({fit_lbl})"]
    ylab = ["mV", "mV per e-fold of t", "mV"]
    for j in range(3):
        ax[j].set_xscale("log")
        ax[j].set_xlabel("time after interrupt (s)", color=INK)
        ax[j].set_ylabel(ylab[j], color=INK)
        ax[j].set_title(titles[j], color=INK, fontsize=11, loc="left")
        ax[j].grid(True, color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax[j].spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax[j].spines[s].set_color(INK2)
        ax[j].tick_params(colors=INK2)
    ax[0].legend(title="pulse: i (A/cm²); dashed = not fitted", fontsize=7, title_fontsize=8, ncol=2, frameon=False)
    out = a.out or os.path.splitext(os.path.splitext(a.file)[0])[0] + "_film_checks.png"
    fig.savefig(out, dpi=150)
    T.to_csv(os.path.splitext(out)[0] + ".csv", index=False, float_format="%.6g")
    print(f"\nwrote {out} and {os.path.splitext(out)[0]}.csv")


if __name__ == "__main__":
    main()