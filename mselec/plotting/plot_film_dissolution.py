"""Salt-film growth and dissolution above the limiting current: predicted vs measured, per pulse.

Picture: above i_lim the cathode surface is pinned at the liquidus and the supply shortfall (i - i_lim) t_hold is
stored as film. After the interrupt the electrode no longer consumes, the same limiting supply dissolves the film with
the surface still pinned (a voltage shelf), and when the film is gone the surface relaxes (a late spike in -dV/dln t).

  dissolution delay   t_d = t_hold (i - i_lim) / i_lim            (film composition cancels)
  shelf voltage       V_shelf - V0 = eta_c(x_pin -> x_b) (+ anode part, relaxed by then unless the anode also has film)

Per pulse this script measures t_hold (from the trace before the interrupt), the spike time t_d and the shelf voltage
just before it; inverts t_d for i_lim; inverts the shelf for the pinned composition x_pin; and compares:
  - i_lim from the dissolution delays (one value for all pulses?)
  - i_lim from the relaxation fit (K_c from --fit) with the surface at the equilibrium liquidus x_lo
  - i_lim from the same K_c with the surface at x_pin (supersaturation, if x_pin < x_lo)
Figure: per pulse, V(t) with the predicted shelf levels and delays, and -dV/dln t with the measured spike.

Needs the trace with at least the hold before each interrupt (e.g. trim_interrupts.py --pre 1500 --post 1500).
Usage (from the repository root):
  $PY saltdb/plotting/plot_film_dissolution.py "runs/RUN-A/<full>_interrupts.csv.gz" \
      --fit "runs/RUN-A/run_a_interrupts_dshape_n0_asym_fast_diag.csv" \
      --table logs/act_table.npz --T-C 655 --x-b 0.44 --c-T 3.0e4 --area 30e-4 --pulses 6-9
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

F, RG = 96485.33212, 8.314462618
INK, INK2, GRID, DATA = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#9c9c9c"
C_MODEL, C_FILM, C_OBS = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3


class Thermo:
    def __init__(self, path, T_C, t_al, refine=20):
        Z = np.load(path, allow_pickle=True)
        Ts = np.asarray(Z["T_C"], float)
        k = int(np.argmin(np.abs(Ts - T_C)))
        x, g = np.asarray(Z["x"], float), np.asarray(Z["gamma"], float)[0, k]
        self.x = np.linspace(x[0], x[-1], (len(x) - 1) * refine + 1)
        d = np.interp(self.x, x, g) * (1 + 2 * self.x) / (1 - self.x)
        cum = lambda f: np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(self.x))])
        self.phi, self.G = cum(d), cum(d / self.x)
        self.c = RG * (T_C + 273.15) / (3 * F) * (1 - t_al)
        self.edges = {str(s): float(xe) for tc, s, xe in zip(Z["edge_T_C"], Z["edge_side"], Z["edge_x"])
                      if abs(float(tc) - T_C) < 1e-6} if "edge_T_C" in Z.files else {}

    def Phi(self, x):
        return np.interp(x, self.x, self.phi)

    def eta(self, x1, x2):  # (RT/3F)(1-t) int_{x1}^{x2} Phi'/x dx
        return self.c * (np.interp(x2, self.x, self.G) - np.interp(x1, self.x, self.G))

    def x_of_eta_c(self, eta, x_b):  # cathode: eta = eta(x -> x_b), x < x_b
        xs = self.x[self.x < x_b][::-1]
        return float(np.interp(eta, self.eta(xs, x_b), xs))


def pulse_data(g, area):
    g = g.sort_values("t_rel")
    pre = g[g.t_rel < -0.1]
    I_on = float(g[(g.t_rel > -2) & (g.t_rel < -0.1)].I.median())
    low, t, t_start, run = pre.I.values < 0.3 * I_on, pre.t_rel.values, np.nan, 0
    for j in range(len(low)):  # start of the hold = end of the last >= 1 s stretch at low current
        run = run + 1 if low[j] else 0
        if run >= 50:
            t_start = t[j]
    post = g[g.t_rel > 0]
    back = post[post.I.abs() > 0.5]
    t_stop = (float(back.t_rel.min()) if len(back) else float(post.t_rel.max())) - 0.1
    r = post[(post.t_rel >= 0.03) & (post.t_rel <= t_stop)]
    return dict(i=I_on / area / 1e4, hold=-t_start if np.isfinite(t_start) else np.nan,
                hold_lower_bound=not np.isfinite(t_start), t=r.t_rel.values, V=r.V.values, rest=t_stop)


def log_rate(t, V, per_decade=12):
    e = 10 ** np.arange(np.log10(t.min()), np.log10(t.max()), 1 / per_decade)
    idx = np.digitize(t, e)
    tb = np.array([np.exp(np.log(t[idx == j]).mean()) for j in np.unique(idx)])
    Vb = np.array([V[idx == j].mean() for j in np.unique(idx)])
    return tb, Vb, -np.gradient(Vb, np.log(tb))


def spike(tb, rate, rest):
    """Late peak of -dV/dln t after 30 s that stands above the 10-30 s level; NaN if none before the rest ends."""
    m = (tb > 30) & (tb < 0.97 * rest)
    base = np.median(rate[(tb > 10) & (tb < 30)]) if ((tb > 10) & (tb < 30)).any() else np.nan
    if m.sum() < 3:
        return np.nan, base
    j = int(np.argmax(rate[m]))
    return (float(tb[m][j]) if rate[m][j] > 1.3 * base else np.nan), base


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="interrupts CSV with the full hold before each interrupt")
    ap.add_argument("--fit", required=True, help="relaxation fit CSV (fit_elt_dshape.py), for D_Al0, delta_c, V0")
    ap.add_argument("--table", required=True)
    ap.add_argument("--T-C", type=float, required=True)
    ap.add_argument("--x-b", type=float, required=True)
    ap.add_argument("--c-T", type=float, required=True)
    ap.add_argument("--area", type=float, required=True)
    ap.add_argument("--t-al", type=float, default=0.02)
    ap.add_argument("--pulses", default="6-9")
    ap.add_argument("--out", help="figure path (default: <file stem>_film_dissolution.png)")
    a = ap.parse_args(argv)

    th = Thermo(a.table, a.T_C, a.t_al)
    x_lo, x_hi = th.edges.get("low", np.nan), th.edges.get("high", np.nan)
    P = pd.read_csv(a.fit)
    if "holdout" in P:
        P = P[P["holdout"] != True]  # noqa: E712
    D0, dc, da = float(P.D_Al0.iloc[0]), float(P.delta_c_m.mean()), float(P.delta_a_m.mean())
    V0 = float(P.V0.median())
    K_c, K_a = a.c_T * D0 / dc, a.c_T * D0 / da
    pb = th.Phi(a.x_b)
    i_model_c = 3 * F * K_c * (pb - th.Phi(x_lo)) / 1e4
    i_model_a = 3 * F * K_a * (th.Phi(x_hi) - pb) / 1e4
    eta_c_lim, eta_a_lim = th.eta(x_lo, a.x_b), th.eta(a.x_b, x_hi)
    print(f"relaxation fit: D_Al,0 {D0:.3g}, delta_c {1e6 * dc:.0f} um, delta_a {1e6 * da:.0f} um, V0 {1e3 * V0:.1f} mV "
          f"-> K_c {K_c:.3g}, K_a {K_a:.3g} mol/m2/s")
    print(f"equilibrium liquidus x_lo {x_lo:.4f}, x_hi {x_hi:.4f}: i_lim cathode {i_model_c:.3f}, anode {i_model_a:.3f} "
          f"A/cm2; eta at the liquidus: cathode {1e3 * eta_c_lim:.0f} mV, anode {1e3 * eta_a_lim:.0f} mV")

    pulses = []
    for part in a.pulses.split(","):
        lo_, _, hi_ = part.partition("-")
        pulses += list(range(int(lo_), int(hi_ or lo_) + 1))
    d = pd.read_csv(a.file)
    rows, data = [], {}
    for k in pulses:
        p = pulse_data(d[d.pulse == k], a.area)
        tb, Vb, rate = log_rate(p["t"], p["V"])
        t_d, base = spike(tb, rate, p["rest"])
        i_film = p["i"] * p["hold"] / (p["hold"] + t_d) if np.isfinite(t_d) else np.nan
        # shelf: V just before the spike (0.8-0.95 t_d), minus V0
        if np.isfinite(t_d):
            m = (p["t"] > 0.8 * t_d) & (p["t"] < 0.95 * t_d)
            eta_shelf = float(np.median(p["V"][m])) - V0
            x_pin = th.x_of_eta_c(eta_shelf, a.x_b)
            i_pin = 3 * F * K_c * (pb - th.Phi(x_pin)) / 1e4
        else:
            eta_shelf = x_pin = i_pin = np.nan
        rows.append(dict(pulse=k, i_A_cm2=p["i"], hold_s=p["hold"], rest_s=p["rest"], t_dissolve_s=t_d,
                         i_lim_from_delay=i_film, eta_shelf_mV=1e3 * eta_shelf, x_pin=x_pin,
                         i_lim_from_shelf=i_pin, note=("hold >= trace window" if p["hold_lower_bound"] else "")
                         + ("" if np.isfinite(t_d) else "no spike before the rest ends")))
        data[k] = (p, tb, rate, t_d)
    T = pd.DataFrame(rows)
    i_film = float(np.nanmedian(T.i_lim_from_delay)) if T.i_lim_from_delay.notna().any() else np.nan
    pd.set_option("display.width", 200)
    print("\nper pulse: t_dissolve = late spike in -dV/dln t; i_lim_from_delay = i t_hold/(t_hold + t_d); eta_shelf = "
          "V - V0 just before the spike; x_pin = cathode surface composition that gives it; i_lim_from_shelf = 3F K_c "
          "[Phi(x_b) - Phi(x_pin)]")
    print(T.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\ni_lim: relaxation fit at the equilibrium liquidus {i_model_c:.3f}; from the dissolution delays (median) "
          f"{i_film:.3f}; from the shelves (median) {np.nanmedian(T.i_lim_from_shelf):.3f} A/cm2")

    # ---------------------------------------------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(pulses)
    fig, ax = plt.subplots(2, n, figsize=(3.6 * n, 6.6), constrained_layout=True, sharex="col")
    ax = np.atleast_2d(ax).reshape(2, n)
    for j, k in enumerate(pulses):
        p, tb, rate, t_d = data[k]
        a0, a1 = ax[0, j], ax[1, j]
        a0.plot(p["t"], 1e3 * p["V"], color=DATA, lw=1, label="data")
        a0.axhline(1e3 * (V0 + eta_c_lim), color=C_MODEL, lw=1.2, ls=(0, (4, 2)), label="cathode at liquidus")
        a0.axhline(1e3 * (V0 + eta_c_lim + eta_a_lim), color=C_MODEL, lw=1.2, ls=(0, (1, 2)),
                   label="both at liquidus")
        a1.plot(tb, 1e3 * rate, color=INK, lw=1.4)
        for ax_ in (a0, a1):
            for il, c, lab in ((i_model_c, C_MODEL, f"predicted, i_lim {i_model_c:.3f}"),
                               (i_film, C_FILM, f"predicted, i_lim {i_film:.3f}")):
                if np.isfinite(p["hold"]) and p["i"] > il:
                    tp = p["hold"] * (p["i"] - il) / il
                    ax_.axvline(tp, color=c, lw=1.6, label=lab if ax_ is a0 else None)
            if np.isfinite(t_d):
                ax_.axvline(t_d, color=C_OBS, lw=1.6, ls=(0, (3, 1.5)), label="measured" if ax_ is a0 else None)
            ax_.axvline(p["rest"], color=INK2, lw=0.8, ls=":")
            ax_.set_xscale("log")
            ax_.grid(True, color=GRID, lw=0.8)
            for s in ("top", "right"):
                ax_.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax_.spines[s].set_color(INK2)
            ax_.tick_params(colors=INK2, labelsize=8)
        a0.set_title(f"pulse {k} · {p['i']:.3f} A/cm² · hold {p['hold']:.0f} s", color=INK, fontsize=10, loc="left")
        a1.set_xlabel("time after interrupt (s)", color=INK, fontsize=9)
        if j == 0:
            a0.set_ylabel("V (mV)", color=INK, fontsize=9)
            a1.set_ylabel("−dV/d ln t (mV)", color=INK, fontsize=9)
    ax[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    out = a.out or os.path.splitext(os.path.splitext(a.file)[0])[0] + "_film_dissolution.png"
    fig.savefig(out, dpi=150)
    T.to_csv(os.path.splitext(out)[0] + ".csv", index=False, float_format="%.6g")
    print(f"wrote {out} and {os.path.splitext(out)[0]}.csv")


if __name__ == "__main__":
    main()
