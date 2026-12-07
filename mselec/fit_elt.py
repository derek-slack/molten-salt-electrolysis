"""Full-transient fits of measured current interrupts (ELT runs), one pulse at a time, with t_Al from conductivity.

For each pulse in a trimmed interrupt file (trim_interrupts.py output: pulse, status, t_star, t_rel, V, I):
  1. window: V_on = mean on-voltage over [-2, -0.05] s; i_on = mean current there / area;
     relaxation samples from --t-start after t* to the end of the rest (current back on), averaged in blocks of
     --bin samples; noise sd estimated from the sample-to-sample scatter late in the rest.
  2. fit R, D_eff, delta, V0 with transient_fit.fit_window (single shooting, t_Al held fixed).
  3. t_Al from the conductivity (procedure note eq. 7): t = alpha D_Al, alpha = 9 F^2 c_T x_b / (R T kappa), with
     D_eff = D_Al (1 - t). Solve for D_Al, update t, refit; repeat --iters times.
  4. report K = c_T D_Al / delta and the steady surface compositions x_c, x_a, flagged if they leave the
     activity table (the model clips there, so the fit is not valid).

Usage (from the repository root, GPU recommended):
  $PY saltdb/electrochem/fit_elt.py "runs/RUN-A/..._interrupts.csv.gz" --pulses 1-5 \
      --table logs/act_table.npz --table-T 650 --T-C 655 --x-b 0.44 --c-T 3.0e4 --kappa 80 --area 30e-4
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

F, RG = 96485.33212, 8.314462618


# ------------------------------------------------------------------------------------------------ windows (numpy)
def parse_pulses(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def window_arrays(g, area, t_start, nbin, on_window=(-2.0, -0.05)):
    """Return dict(t, V, V_on, i_on, sigma, sigma_raw, t_end, status) for one pulse's rows."""
    g = g.sort_values("t_rel")
    on = g[(g.t_rel >= on_window[0]) & (g.t_rel <= on_window[1])]
    on = on[on.I > 0.9 * on.I.median()]
    V_on, I_on = float(on.V.mean()), float(on.I.mean())

    post = g[g.t_rel > 0]
    back_on = post[post.I.abs() > 0.5]
    t_stop = float(back_on.t_rel.min()) - 0.1 if len(back_on) else float(post.t_rel.max())
    r = post[(post.t_rel >= t_start) & (post.t_rel <= t_stop)]
    n = (len(r) // nbin) * nbin
    t = r.t_rel.values[:n].reshape(-1, nbin).mean(1)
    V = r.V.values[:n].reshape(-1, nbin).mean(1)

    tail = r.V.values[-min(len(r), 3000):]  # last ~60 s of the rest
    sigma_raw = max(float(np.std(np.diff(tail)) / np.sqrt(2)), 1e-3 / np.sqrt(12))  # >= 1 mV quantisation
    return dict(t=t, V=V, V_on=V_on, i_on=I_on / area, I_on=I_on, sigma=sigma_raw / np.sqrt(nbin),
                sigma_raw=sigma_raw, t_end=float(t[-1]), status=str(g.status.iloc[0]))


def d_al_from_deff(D_eff, alpha):
    """Smaller root of D_eff = D_Al (1 - alpha D_Al); None if D_eff exceeds the maximum 1/(4 alpha)."""
    disc = 1.0 - 4.0 * alpha * D_eff
    if disc < 0:
        return None
    return (1.0 - np.sqrt(disc)) / (2.0 * alpha)


# --------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--pulses", default="1-5")
    ap.add_argument("--area", type=float, required=True, help="electrode area, m^2 (30 cm^2 = 30e-4)")
    ap.add_argument("--T-C", type=float, required=True, help="run temperature, C")
    ap.add_argument("--table", required=True, help="activity table .npz")
    ap.add_argument("--table-T", type=float, help="table temperature to use if T-C is not in the table")
    ap.add_argument("--x-b", type=float, required=True)
    ap.add_argument("--c-T", type=float, required=True, help="mol/m^3")
    ap.add_argument("--kappa", type=float, required=True, help="bath conductivity, S/m")
    ap.add_argument("--t-al", type=float, default=0.02, help="starting t_Al")
    ap.add_argument("--iters", type=int, default=3, help="t_Al updates")
    ap.add_argument("--t-start", type=float, default=0.05, help="first relaxation time used, s")
    ap.add_argument("--bin", type=int, default=5, help="samples averaged per point")
    ap.add_argument("--n-z", type=int, default=41)
    ap.add_argument("--guess", default="auto", help="R,D_eff,delta,V0 or 'auto'")
    ap.add_argument("--dry", action="store_true", help="only build and print the windows (no JAX)")
    ap.add_argument("--out", help="results CSV (default: next to the input)")
    ap.add_argument("--curves", metavar="FITS_CSV",
                    help="no fitting: evaluate the model at the estimates in this _fits.csv and save data + model "
                         "curves to <input>_curves.npz (one forward solve per pulse)")
    a = ap.parse_args(argv)

    d = pd.read_csv(a.file)
    T = a.T_C + 273.15
    alpha = 9 * F**2 * a.c_T * a.x_b / (RG * T * a.kappa)
    print(f"alpha = {alpha:.4g} s/m^2  ->  D_eff can be at most 1/(4 alpha) = {1 / (4 * alpha):.3g} m^2/s")

    wins = {}
    print(f"{'pulse':>5s} {'status':16s} {'I_on':>6s} {'i_on A/m2':>9s} {'V_on':>7s} {'n':>5s} {'t_end':>6s} "
          f"{'V(first)':>8s} {'V(last)':>8s} {'noise mV':>8s}")
    for k in parse_pulses(a.pulses):
        g = d[d.pulse == k]
        if g.empty:
            print(f"{k:5d} not in file")
            continue
        w = window_arrays(g, a.area, a.t_start, a.bin)
        wins[k] = w
        print(f"{k:5d} {w['status']:16s} {w['I_on']:6.2f} {w['i_on']:9.1f} {w['V_on']:7.4f} {len(w['t']):5d} "
              f"{w['t_end']:6.1f} {w['V'][0]:8.4f} {w['V'][-1]:8.4f} {1e3 * w['sigma_raw']:8.2f}")
    if a.dry or not wins:
        return

    # ---- JAX part
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import transient_fit as TF  # noqa: E402
    E = TF.E

    xk, gk = E.load_gamma(a.table, a.table_T if a.table_T is not None else a.T_C, 0)
    lo, hi = float(xk[0]), float(xk[-1])
    t_end = max(w["t_end"] for w in wins.values()) + 1.0
    print(f"activity table x range {lo:.3f}-{hi:.3f}; x_b {a.x_b}")

    models = {}

    def model_for(t_al):
        key = round(t_al, 4)
        if key not in models:
            models[key] = TF.TransientModel(xk, gk, T_C=a.T_C, x_b=a.x_b, area=a.area, c_T=a.c_T, t_al=key,
                                            n_z=a.n_z, t_end=t_end, offset=True)
        return models[key]

    thermo = E.JaxThermo(xk, gk)
    phi_b = float(thermo.phi(np.asarray(a.x_b)))
    phi_lo, phi_hi = float(thermo.phi(np.asarray(lo))), float(thermo.phi(np.asarray(hi)))

    if a.curves:
        fits = pd.read_csv(a.curves).set_index("pulse")
        save = {}
        for k, w in wins.items():
            if k not in fits.index:
                print(f"pulse {k}: not in {a.curves}, skipped")
                continue
            f = fits.loc[k]
            theta = {"R": float(f.R_ohm), "D_eff": float(f.D_eff), "delta": float(f.delta_m), "V0": float(f.V0)}
            iw = TF.InterruptWindow(t=w["t"], V=w["V"], V_on=w["V_on"], i_on=w["i_on"], T_C=a.T_C, x_b=a.x_b,
                                    area=a.area, name=f"pulse {k}")
            m = model_for(float(f.t_al)).predict(theta, iw)
            save[f"p{k}_t"], save[f"p{k}_V"], save[f"p{k}_model"] = w["t"], w["V"], m[1:]
            save[f"p{k}_Von"] = np.array([w["V_on"], m[0], w["I_on"], w["i_on"], w["sigma"]])
            r = 1e3 * (m[1:] - w["V"])
            print(f"pulse {k}: V_on data {w['V_on']:.4f} model {m[0]:.4f}; relaxation rms {np.sqrt(np.mean(r**2)):.2f} mV")
        out = os.path.splitext(os.path.splitext(a.file)[0])[0] + "_curves.npz"
        np.savez_compressed(out, **save)
        print(f"wrote {out}")
        return

    rows = []
    for k, w in wins.items():
        iw = TF.InterruptWindow(t=w["t"], V=w["V"], V_on=w["V_on"], i_on=w["i_on"], T_C=a.T_C, x_b=a.x_b,
                                area=a.area, name=f"pulse {k}")
        if a.guess == "auto":
            R0 = (w["V_on"] - w["V"][0]) / w["I_on"]
            guess = {"R": max(R0, 1e-3), "D_eff": 1e-10, "delta": 7e-5, "V0": float(np.median(w["V"][-20:]))}
        else:
            guess = dict(zip(["R", "D_eff", "delta", "V0"], (float(v) for v in a.guess.split(","))))

        t_al, note, t_used = a.t_al, "", a.t_al
        for it in range(a.iters + 1):
            t_used = t_al
            t0 = time.time()
            res = TF.fit_window(model_for(t_al), iw, guess, w["sigma"])
            est = res.estimate
            D_al = d_al_from_deff(est["D_eff"], alpha)
            print(f"\npulse {k}, iteration {it}, t_Al {t_al:.4f} ({time.time() - t0:.1f} s): " + res.report())
            if D_al is None:
                note = f"D_eff {est['D_eff']:.3g} exceeds 1/(4 alpha): inconsistent with kappa {a.kappa} S/m"
                print("  " + note)
                break
            t_new = alpha * D_al
            guess = dict(est)
            if abs(t_new - t_al) < 2e-3 or it == a.iters:
                t_al = t_new
                break
            t_al = t_new

        t_implied = t_al
        t_al = t_used  # the value the reported fit was made with
        D_al = est["D_eff"] / (1 - t_al)
        K = a.c_T * D_al / est["delta"]
        if abs(t_implied - t_used) > 2e-3:
            note = (note + "; " if note else "") + f"t_Al not converged (fit {t_used:.3f}, kappa implies {t_implied:.3f})"
        dphi = w["i_on"] * est["delta"] / (3 * F * a.c_T * D_al)  # steady Phi drop across each layer
        x_c = float(thermo.phi_inv(np.asarray(phi_b - dphi), a.x_b))
        x_a = float(thermo.phi_inv(np.asarray(phi_b + dphi), a.x_b))
        clipped = (phi_b - dphi < phi_lo) or (phi_b + dphi > phi_hi)
        if clipped:
            note = (note + "; " if note else "") + "surface composition outside the activity table: fit not valid"
        rows.append(dict(pulse=k, status=w["status"], i_on_A_m2=w["i_on"], V_on=w["V_on"],
                         R_ohm=est["R"], R_sd_rel=res.sd["R"], D_eff=est["D_eff"], D_eff_sd_rel=res.sd["D_eff"],
                         delta_m=est["delta"], delta_sd_rel=res.sd["delta"], V0=est["V0"], t_al=t_al, D_al=D_al,
                         K_mol_m2_s=K, x_c=x_c, x_a=x_a, clipped=clipped, chi2_red=res.chi2,
                         rms_mV=1e3 * w["sigma"] * np.sqrt(np.mean(res.residuals[1:] ** 2)), note=note))
        r = rows[-1]
        print(f"  => R {r['R_ohm']:.4f} Ohm  D_eff {r['D_eff']:.3g}  delta {1e6 * r['delta_m']:.0f} um  "
              f"t_Al {r['t_al']:.3f}  D_Al {r['D_al']:.3g}  K {r['K_mol_m2_s']:.3g} mol/m2/s  "
              f"x_c {x_c:.3f} x_a {x_a:.3f}{'  CLIPPED' if clipped else ''}  rms {r['rms_mV']:.2f} mV")

    out = a.out or os.path.splitext(os.path.splitext(a.file)[0])[0] + "_fits.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()