"""Joint full-transient fit of several early interrupts, as the method and procedure notes intend.

Differences from fit_elt.py (one pulse at a time):
  * D_Al is a melt property: ONE D_eff = D_Al (1 - t_Al) shared by all pulses (procedure note 4.3).
  * Each pulse keeps its own delta_k (hence K_k = c_T D_Al / delta_k) and its own offset V0_k.
  * Only the relaxation eta_tot(t) is fitted (method note 6.2.2); V_on is not, so R_Omega is not a fit parameter.
  * R_Omega per pulse comes from the sqrt(t) extrapolation (method note 6 / procedure note 4.1):
    eta_tot = intercept of V against sqrt(t) over --sqrt-window (default 0.1-0.5 s) on the raw samples,
    R_Omega = (V_on - eta_tot) / I.
  * t_Al from the conductivity (eq. 5), updated between rounds as in fit_elt.py.
  * Symmetric layers (delta_c = delta_a) at each pulse, per method note 6.2 for the first interrupts.

The Jacobian is assembled block-wise (V0_k analytic, delta_k touches only pulse k), so each iteration costs
(2 x number of pulses) forward solves rather than one per parameter per pulse.

Usage (from the repository root, JAX python):
  $JPY saltdb/electrochem/fit_elt_joint.py "runs/RUN-A/..._interrupts.csv.gz" --pulses 1-5 --bin 25 \
      --table logs/act_table.npz --table-T 650 --T-C 655 --x-b 0.44 --c-T 3.0e4 --kappa 80 --area 30e-4
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_elt import F, RG, d_al_from_deff, parse_pulses, window_arrays  # noqa: E402


def sqrt_t_eta(g, lo, hi):
    """eta_tot at t* from a straight line of V against sqrt(t) over [lo, hi] s, raw samples."""
    s = g[(g.t_rel >= lo) & (g.t_rel <= hi)]
    p = np.polyfit(np.sqrt(s.t_rel.values), s.V.values, 1)
    return float(p[1]), float(p[0])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--pulses", default="1-5")
    ap.add_argument("--area", type=float, required=True, help="m^2")
    ap.add_argument("--T-C", type=float, required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--table-T", type=float)
    ap.add_argument("--x-b", type=float, required=True)
    ap.add_argument("--c-T", type=float, required=True, help="mol/m^3")
    ap.add_argument("--kappa", type=float, required=True, help="S/m")
    ap.add_argument("--t-al", type=float, default=0.02, help="starting t_Al")
    ap.add_argument("--iters", type=int, default=2, help="t_Al updates")
    ap.add_argument("--t-start", type=float, default=0.05)
    ap.add_argument("--bin", type=int, default=25)
    ap.add_argument("--sqrt-window", default="0.1,0.5", help="s, for the sqrt(t) extrapolation")
    ap.add_argument("--n-z", type=int, default=41)
    ap.add_argument("--dry", action="store_true", help="windows and sqrt(t) R_Omega only (no JAX)")
    a = ap.parse_args(argv)

    d = pd.read_csv(a.file)
    T = a.T_C + 273.15
    alpha = 9 * F**2 * a.c_T * a.x_b / (RG * T * a.kappa)
    lo_s, hi_s = (float(v) for v in a.sqrt_window.split(","))

    pulses, wins = [], {}
    print(f"{'pulse':>5s} {'i A/cm2':>8s} {'V_on':>7s} {'eta_tot(sqrt t)':>15s} {'R_Omega':>8s} {'n':>5s} {'noise mV':>8s}")
    for k in parse_pulses(a.pulses):
        g = d[d.pulse == k]
        if g.empty:
            continue
        w = window_arrays(g, a.area, a.t_start, a.bin)
        w["eta0"], w["sqrt_slope"] = sqrt_t_eta(g, lo_s, hi_s)
        w["R_sqrt"] = (w["V_on"] - w["eta0"]) / w["I_on"]
        wins[k] = w
        pulses.append(k)
        print(f"{k:5d} {w['i_on'] / 1e4:8.3f} {w['V_on']:7.4f} {w['eta0']:15.4f} {w['R_sqrt']:8.4f} "
              f"{len(w['t']):5d} {1e3 * w['sigma_raw']:8.2f}")
    if a.dry or not pulses:
        return

    import transient_fit as TF  # noqa: E402
    from scipy.optimize import least_squares  # noqa: E402
    E = TF.E

    xk, gk = E.load_gamma(a.table, a.table_T if a.table_T is not None else a.T_C, 0)
    t_end = max(w["t_end"] for w in wins.values()) + 1.0
    thermo = E.JaxThermo(xk, gk)
    phi_b = float(thermo.phi(np.asarray(a.x_b)))
    phi_lo, phi_hi = float(thermo.phi(np.asarray(xk[0]))), float(thermo.phi(np.asarray(xk[-1])))
    iw = {k: TF.InterruptWindow(t=w["t"], V=w["V"], V_on=w["V_on"], i_on=w["i_on"], T_C=a.T_C, x_b=a.x_b,
                                area=a.area, name=f"pulse {k}") for k, w in wins.items()}
    n = len(pulses)
    # z = [log(D_eff/1e-9), log(delta_k/1e-3) x n, V0_k/1e-3 x n]
    def unpack(z):
        return 1e-9 * np.exp(z[0]), 1e-3 * np.exp(z[1:1 + n]), 1e-3 * z[1 + n:]

    def relax(model, D_eff, delta, k):
        th = {"R": 0.1, "D_eff": D_eff, "delta": delta}  # R does not enter the relaxation; V0 added outside
        return model.predict(th, iw[k])[1:]

    t_al, note = a.t_al, ""
    z = np.concatenate([[np.log(1.2e-11 / 1e-9)], np.full(n, np.log(1.3e-4 / 1e-3)),
                        [1e3 * float(np.median(wins[k]["V"][-20:])) for k in pulses]])
    h = 1e-5
    for rnd in range(a.iters + 1):
        model = TF.TransientModel(xk, gk, T_C=a.T_C, x_b=a.x_b, area=a.area, c_T=a.c_T, t_al=t_al,
                                  n_z=a.n_z, t_end=t_end, offset=False)
        cache = {}

        def base(zz):
            key = zz.tobytes()
            if key not in cache:
                cache.clear()
                D, dl, _ = unpack(zz)
                cache[key] = [relax(model, D, dl[j], k) for j, k in enumerate(pulses)]
            return cache[key]

        def resid(zz):
            _, _, V0 = unpack(zz)
            m = base(zz)
            return np.concatenate([(m[j] + V0[j] - wins[k]["V"]) / wins[k]["sigma"] for j, k in enumerate(pulses)])

        def jac(zz):
            D, dl, _ = unpack(zz)
            m = base(zz)
            sizes = [len(wins[k]["t"]) for k in pulses]
            J = np.zeros((sum(sizes), 1 + 2 * n))
            row = 0
            Dp = 1e-9 * np.exp(zz[0] + h)
            for j, k in enumerate(pulses):
                s, sg = sizes[j], wins[k]["sigma"]
                J[row:row + s, 0] = (relax(model, Dp, dl[j], k) - m[j]) / h / sg
                J[row:row + s, 1 + j] = (relax(model, D, 1e-3 * np.exp(zz[1 + j] + h), k) - m[j]) / h / sg
                J[row:row + s, 1 + n + j] = 1e-3 / sg
                row += s
            return J

        t0 = time.time()
        r = least_squares(resid, z, jac=jac, x_scale="jac")
        z = r.x
        D_eff, dl, V0 = unpack(z)
        chi2 = 2 * r.cost / (r.fun.size - z.size)
        cov = np.linalg.inv(r.jac.T @ r.jac) * chi2
        sd = np.sqrt(np.diag(cov))
        D_al_k = d_al_from_deff(D_eff, alpha)
        print(f"\nround {rnd}: t_Al {t_al:.4f}, {r.nfev} evaluations, {time.time() - t0:.0f} s, reduced chi^2 "
              f"{chi2:.1f} ({r.message})")
        print(f"  D_eff {D_eff:.4g} m2/s (1-sd {100 * sd[0]:.1f}%)")
        if D_al_k is None:
            print(f"  D_eff exceeds 1/(4 alpha) = {1 / (4 * alpha):.3g}: inconsistent with kappa; stopping")
            break
        t_new = alpha * D_al_k
        if abs(t_new - t_al) < 2e-3 or rnd == a.iters:
            note = "" if abs(t_new - t_al) < 2e-3 else f"t_Al not converged (fit {t_al:.4f}, kappa implies {t_new:.4f})"
            break
        t_al = t_new

    D_al = D_eff / (1 - t_al)
    corr = cov / np.outer(sd, sd)
    print(f"\nshared: D_eff {D_eff:.4g} (+-{100 * sd[0]:.1f}%)  t_Al {t_al:.4f}  D_Al {D_al:.4g} m2/s  {note}")
    print(f"{'pulse':>5s} {'i A/cm2':>8s} {'delta um':>9s} {'sd%':>5s} {'K mol/m2/s':>11s} {'x_c':>6s} {'x_a':>6s} "
          f"{'V0 mV':>6s} {'rms mV':>7s} {'R_sqrt':>7s}")
    rows, curves = [], {}
    m_all = base(z)
    for j, k in enumerate(pulses):
        w = wins[k]
        K = a.c_T * D_al / dl[j]
        dphi = w["i_on"] / (3 * F * K)
        x_c = float(thermo.phi_inv(np.asarray(phi_b - dphi), a.x_b))
        x_a = float(thermo.phi_inv(np.asarray(phi_b + dphi), a.x_b))
        clipped = (phi_b - dphi < phi_lo) or (phi_b + dphi > phi_hi)
        res = 1e3 * (m_all[j] + V0[j] - w["V"])
        rms = float(np.sqrt(np.mean(res**2)))
        print(f"{k:5d} {w['i_on'] / 1e4:8.3f} {1e6 * dl[j]:9.1f} {100 * sd[1 + j]:5.1f} {K:11.4g} {x_c:6.3f} {x_a:6.3f} "
              f"{1e3 * V0[j]:6.2f} {rms:7.2f} {w['R_sqrt']:7.4f}{'  CLIPPED' if clipped else ''}")
        rows.append(dict(pulse=k, i_on_A_m2=w["i_on"], V_on=w["V_on"], eta_tot_sqrt=w["eta0"], R_ohm_sqrt=w["R_sqrt"],
                         D_eff_shared=D_eff, D_eff_sd_rel=sd[0], t_al=t_al, D_al=D_al, delta_m=dl[j],
                         delta_sd_rel=sd[1 + j], K_mol_m2_s=K, x_c=x_c, x_a=x_a, clipped=clipped, V0=V0[j],
                         rms_mV=rms, chi2_red=chi2, note=note))
        curves[f"p{k}_t"], curves[f"p{k}_V"], curves[f"p{k}_model"] = w["t"], w["V"], m_all[j] + V0[j]
        curves[f"p{k}_Von"] = np.array([w["V_on"], np.nan, w["I_on"], w["i_on"], w["sigma"]])
    print("correlation of D_eff with delta_k: " + " ".join(f"{corr[0, 1 + j]:+.2f}" for j in range(n)))

    stem = os.path.splitext(os.path.splitext(a.file)[0])[0]
    pd.DataFrame(rows).to_csv(stem + "_joint.csv", index=False, float_format="%.6g")
    np.savez_compressed(stem + "_joint_curves.npz", **curves)
    print(f"\nwrote {stem}_joint.csv and {stem}_joint_curves.npz")


if __name__ == "__main__":
    main()
