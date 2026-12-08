"""Per-interrupt cathode fit with the anode held at the first interrupt (procedure note 4.4-4.5, full transient).

Framework
  * Pulse 1 (before any deposits) is symmetric: K_a = K_c = K_1. Its transient fit gives D_eff (shared melt
    property, with t_Al from the conductivity) and delta_1.
  * Every later pulse keeps the melt (D_eff, t_Al) and the anode (delta_a = delta_1) fixed; only the cathode layer
    delta_c,j (hence K_c,j = c_T D_Al / delta_c,j) and an offset V0_j are fitted to the relaxation eta_tot(t).
  * R_Omega,j comes from the sqrt(t) extrapolation, as in fit_elt_joint.py (V_on is not fitted).
  * Each pulse is checked before fitting: if the fixed anode puts the anode surface outside the activity table at
    that current, the model cannot be solved and the pulse is reported, not fitted. Surfaces past the liquid-window
    edges are flagged (the model then describes a supersaturated surface: deposition regime).

Inputs for pulse 1: either --first-fit (a CSV from fit_elt.py or fit_elt_joint.py; columns D_eff or D_eff_shared,
delta_m, t_al) with --first, or --D-eff, --delta-a and --t-al directly.

Usage (from the repository root, JAX python):
  $JPY saltdb/electrochem/fit_elt_cathode.py "runs/RUN-A/..._interrupts.csv.gz" --pulses 1-14 --bin 25 \
      --first-fit logs/fit_run_a_p1_655.csv --table logs/act_table.npz --T-C 655 \
      --x-b 0.44 --c-T 3.0e4 --area 30e-4
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_elt import F, parse_pulses, window_arrays  # noqa: E402
from fit_elt_joint import sqrt_t_eta  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--pulses", default="1-14")
    ap.add_argument("--area", type=float, required=True, help="m^2")
    ap.add_argument("--T-C", type=float, required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--table-T", type=float)
    ap.add_argument("--x-b", type=float, required=True)
    ap.add_argument("--c-T", type=float, required=True, help="mol/m^3")
    ap.add_argument("--first-fit", help="CSV with the pulse-1 fit (fit_elt.py or fit_elt_joint.py output)")
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--D-eff", type=float)
    ap.add_argument("--delta-a", type=float, help="m")
    ap.add_argument("--t-al", type=float)
    ap.add_argument("--t-start", type=float, default=0.05)
    ap.add_argument("--bin", type=int, default=25)
    ap.add_argument("--sqrt-window", default="0.1,0.5")
    ap.add_argument("--n-z", type=int, default=41)
    ap.add_argument("--free-anode", action="store_true",
                    help="fit delta_a,j too (D_Al still fixed from pulse 1); the two layers are told apart only by "
                         "their time scales and the curvature of Phi, so several starting ratios are tried")
    ap.add_argument("--ratios", default="1,0.5,2", help="starting delta_c/delta_a for --free-anode")
    ap.add_argument("--predict", action="store_true",
                    help="no fitting: predict every pulse from the pulse-1 parameters alone (delta_c = delta_a = "
                         "delta_1, D_Al and t_Al fixed); V0 = the voltage at the end of that pulse's rest")
    ap.add_argument("--symmetric", action="store_true",
                    help="fit one delta for both electrodes per pulse (delta_c = delta_a), D_Al and t_Al fixed")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    a = ap.parse_args(argv)

    if a.first_fit:
        P = pd.read_csv(a.first_fit).set_index("pulse").loc[a.first]
        D_eff = float(P["D_eff"] if "D_eff" in P else P["D_eff_shared"])
        delta_1, t_al = float(P["delta_m"]), float(P["t_al"])
    else:
        if None in (a.D_eff, a.delta_a, a.t_al):
            raise SystemExit("give --first-fit, or all of --D-eff, --delta-a, --t-al")
        D_eff, delta_1, t_al = a.D_eff, a.delta_a, a.t_al
    D_al = D_eff / (1 - t_al)
    K_a = a.c_T * D_al / delta_1
    print(f"pulse {a.first} (symmetric): D_eff {D_eff:.4g} m2/s, t_Al {t_al:.4f}, D_Al {D_al:.4g}, "
          f"delta_1 {1e6 * delta_1:.1f} um -> K_1 = K_a {K_a:.4g} mol/m2/s (held fixed)")

    d = pd.read_csv(a.file)
    lo_s, hi_s = (float(v) for v in a.sqrt_window.split(","))
    wins = {}
    for k in parse_pulses(a.pulses):
        g = d[d.pulse == k]
        if g.empty:
            continue
        w = window_arrays(g, a.area, a.t_start, a.bin)
        w["eta0"], _ = sqrt_t_eta(g, lo_s, hi_s)
        w["R_sqrt"] = (w["V_on"] - w["eta0"]) / w["I_on"]
        w["t_h"] = float(g.t_star.iloc[0]) / 3600.0
        wins[k] = w

    import transient_fit as TF  # noqa: E402
    from scipy.optimize import least_squares  # noqa: E402
    E = TF.E

    Tt = a.table_T if a.table_T is not None else a.T_C
    xk, gk = E.load_gamma(a.table, Tt, 0)
    Z = np.load(a.table, allow_pickle=True)
    edges = {str(s): float(x) for tc, s, x in zip(Z["edge_T_C"], Z["edge_side"], Z["edge_x"]) if abs(float(tc) - Tt) < 1e-6}
    x_lo, x_hi = edges.get("low", np.nan), edges.get("high", np.nan)
    thermo = E.JaxThermo(xk, gk)
    phi = lambda x: float(thermo.phi(np.asarray(x)))
    x_of = lambda p: float(thermo.phi_inv(np.asarray(p), a.x_b))
    pb, p_lo_tab, p_hi_tab = phi(a.x_b), phi(xk[0]), phi(xk[-1])
    print(f"activity table x {xk[0]:.3f}-{xk[-1]:.3f}; liquid window {x_lo:.4f}-{x_hi:.4f} at {Tt:g} C")

    t_end = max(w["t_end"] for w in wins.values()) + 1.0
    model = TF.TransientModel(xk, gk, T_C=a.T_C, x_b=a.x_b, area=a.area, c_T=a.c_T, t_al=t_al, n_z=a.n_z,
                              t_end=t_end, offset=False, asymmetric=True)

    print(f"\n{'pulse':>5s} {'t_h':>5s} {'i A/cm2':>8s} {'d_c um':>7s} {'sd%':>5s} {'K_c':>10s} {'K_c/K_a':>7s} "
          f"{'x_c':>6s} {'x_a':>6s} {'V0 mV':>6s} {'rms mV':>7s} {'R_sqrt':>7s}  flags")
    rows, curves = [], {}
    for k, w in wins.items():
        i = w["i_on"]
        dphi_a = i / (3 * F * K_a)
        flags = []
        if not (a.free_anode or a.symmetric) and pb + dphi_a > p_hi_tab:
            flags.append("anode outside table (fixed K_a)")
            print(f"{k:5d} {w['t_h']:5.2f} {i / 1e4:8.3f}   -- not fitted: {flags[0]}; R_sqrt {w['R_sqrt']:.4f}")
            rows.append(dict(pulse=k, t_h=w["t_h"], i_A_cm2=i / 1e4, R_ohm_sqrt=w["R_sqrt"], eta_tot_sqrt=w["eta0"],
                             K_a=K_a, flags="; ".join(flags)))
            continue
        iw = TF.InterruptWindow(t=w["t"], V=w["V"], V_on=w["V_on"], i_on=i, T_C=a.T_C, x_b=a.x_b, area=a.area,
                                name=f"pulse {k}")
        fails = [0]

        def relax(dc, da):
            try:
                return model.predict({"R": 0.1, "D_eff": D_eff, "delta_c": dc, "delta_a": da}, iw)[1:]
            except Exception:
                fails[0] += 1
                return np.full(len(w["t"]), 10.0)

        V0_0 = 1e3 * float(np.median(w["V"][-20:]))
        t0 = time.time()
        if a.predict:
            class _R:  # minimal stand-in for a least_squares result
                pass
            r = _R()
            r.x = np.array([np.log(delta_1 / 1e-3), V0_0])
            m_pred = relax(delta_1, delta_1)
            r.fun = (m_pred + 1e-3 * V0_0 - w["V"]) / w["sigma"]
            r.cost = 0.5 * float(np.sum(r.fun ** 2))
            r.jac = np.eye(2)
            dc, da, V0, best_q = delta_1, delta_1, 1e-3 * V0_0, np.nan
        elif a.symmetric:
            def resid(z):
                dd = 1e-3 * np.exp(z[0])
                return (relax(dd, dd) + 1e-3 * z[1] - w["V"]) / w["sigma"]
            r = least_squares(resid, np.array([np.log(delta_1 / 1e-3), V0_0]), diff_step=1e-6, x_scale="jac")
            dc = da = 1e-3 * np.exp(r.x[0])
            V0, best_q = 1e-3 * r.x[1], np.nan
        elif a.free_anode:  # z = [log dc, log da, V0 (mV)]
            def resid(z):
                return (relax(1e-3 * np.exp(z[0]), 1e-3 * np.exp(z[1])) + 1e-3 * z[2] - w["V"]) / w["sigma"]
            best = None
            for q in (float(v) for v in a.ratios.split(",")):
                z0 = np.array([np.log(delta_1 * np.sqrt(q) / 1e-3), np.log(delta_1 / np.sqrt(q) / 1e-3), V0_0])
                rq = least_squares(resid, z0, diff_step=1e-6, x_scale="jac")
                if best is None or rq.cost < best.cost:
                    best, best_q = rq, q
            r = best
            dc, da, V0 = 1e-3 * np.exp(r.x[0]), 1e-3 * np.exp(r.x[1]), 1e-3 * r.x[2]
        else:
            def resid(z):
                return (relax(1e-3 * np.exp(z[0]), delta_1) + 1e-3 * z[1] - w["V"]) / w["sigma"]
            r = least_squares(resid, np.array([np.log(delta_1 / 1e-3), V0_0]), diff_step=1e-6, x_scale="jac")
            dc, da, V0, best_q = 1e-3 * np.exp(r.x[0]), delta_1, 1e-3 * r.x[1], np.nan
        npar = r.x.size
        chi2 = 2 * r.cost / (r.fun.size - npar)
        cov = np.linalg.pinv(r.jac.T @ r.jac) * chi2 if not a.predict else np.full((npar, npar), np.nan)
        sd = np.sqrt(np.diag(cov))
        corr_ca = cov[0, 1] / (sd[0] * sd[1]) if a.free_anode and not a.predict else np.nan
        K_c, K_a_j = a.c_T * D_al / dc, a.c_T * D_al / da
        p_a = pb + i / (3 * F * K_a_j)
        if p_a > p_hi_tab:
            flags.append("anode at table edge: fit not valid")
            x_a = np.nan
        else:
            x_a = x_of(p_a)
            if x_a > x_hi:
                flags.append("anode past liquidus")
        p_c = pb - i / (3 * F * K_c)
        if p_c < p_lo_tab:
            flags.append("cathode at table edge: fit not valid")
            x_c = np.nan
        else:
            x_c = x_of(p_c)
            if x_c < x_lo:
                flags.append("cathode past liquidus")
        if fails[0]:
            flags.append(f"{fails[0]} trial solves rejected")
        rms = 1e3 * w["sigma"] * float(np.sqrt(np.mean(r.fun ** 2)))
        curves[f"p{k}_t"], curves[f"p{k}_V"] = w["t"], w["V"]
        curves[f"p{k}_model"] = w["V"] + w["sigma"] * r.fun
        curves[f"p{k}_info"] = np.array([i / 1e4, dc, da, V0, w["R_sqrt"], w["eta0"], w["V_on"], w["I_on"]])
        extra = (f" d_a {1e6 * da:6.1f} um ({100 * sd[1]:.1f}%) K_a/K_1 {K_a_j / K_a:5.3f} corr(c,a) {corr_ca:+.2f}"
                 f" start {best_q:g}") if a.free_anode else ""
        print(f"{k:5d} {w['t_h']:5.2f} {i / 1e4:8.3f} {1e6 * dc:7.1f} {100 * sd[0]:5.1f} {K_c:10.4g} {K_c / K_a:7.3f} "
              f"{x_c:6.3f} {x_a:6.3f} {1e3 * V0:6.2f} {rms:7.2f} {w['R_sqrt']:7.4f}{extra}  {'; '.join(flags)}"
              f"   ({time.time() - t0:.0f} s)")
        rows.append(dict(pulse=k, t_h=w["t_h"], i_A_cm2=i / 1e4, R_ohm_sqrt=w["R_sqrt"], eta_tot_sqrt=w["eta0"],
                         D_eff=D_eff, t_al=t_al, delta_a_m=da, delta_a_sd_rel=sd[1] if a.free_anode else np.nan,
                         K_1=K_a, K_a=K_a_j, K_a_over_K_1=K_a_j / K_a, corr_c_a=corr_ca, delta_c_m=dc, delta_c_sd_rel=sd[0],
                         K_c=K_c, K_c_over_K_a=K_c / K_a, x_c=x_c, x_a=x_a, V0=V0, rms_mV=rms, chi2_red=chi2,
                         flags="; ".join(flags)))

    stem = os.path.splitext(os.path.splitext(a.file)[0])[0]
    tag = ("_predict" if a.predict else "_sym" if a.symmetric else "_both" if a.free_anode else "_cathode") + a.tag
    pd.DataFrame(rows).to_csv(stem + tag + ".csv", index=False, float_format="%.6g")
    np.savez_compressed(stem + tag + "_curves.npz", **curves)
    print(f"\nwrote {stem}{tag}.csv and {stem}{tag}_curves.npz")


if __name__ == "__main__":
    main()