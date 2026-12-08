"""Joint fit of the early interrupts with a composition-dependent D_Al(Phi) from a FoKL (BSS-ANOVA) expansion.

    D_Al(Phi) = D_Al,0 * exp( sum_{n=1..N} b_n phi_n(u) ),  u = (Phi - Phi(x_lo)) / (Phi(x_hi) - Phi(x_lo))

The GP is a FoKLSpec evaluated by FoKL's JAX evaluator (electrolysis_interrupt.FoKLTransport): input Phi, bounds
Phi(x_lo)..Phi(x_hi), clip, exp link, the first N basis functions of --kernel. FoKL's beta_0 is ln D_Al,0, carried
here by D_eff; b_n are FoKL's beta_1..beta_N. The basis is orthonormal, so the b_n carry the GP prior: each
b_n ~ N(0, beta_sd^2) (added as penalty rows to the least squares). --n-beta 0 gives the constant-D baseline with
the same data and settings, for comparison. The spec is saved as <stem><tag>_spec.json; with the fitted
[ln D_Al,0, b_1..b_N] from the CSV it reproduces D(Phi) through FoKL.evaluate_jax.jax_evaluate.

Shared across pulses: D_eff,0 = D_Al,0 (1 - t_Al) and b_1..b_N (melt properties). Per pulse: delta_k (symmetric
layers, method note 6.2) or delta_c,k and delta_a,k (--asymmetric), and an offset V0_k. Only the relaxation is
fitted; R_Omega comes from the sqrt(t) extrapolation. t_Al is held at the pulse-1 value (t ~ 0.02, so its
composition dependence changes (1 - t) by well under 1%).

With D varying the steady layer is linear in Psi = int g dPhi, and K generalises to
    Psi(x_b) - Psi(x_c) = i delta / (3F c_T D_Al,0)
so the reported x_c, x_a use Psi.

--holdout k: fit without pulse k, then fit only delta_k and V0_k for pulse k with the shared D(Phi) fixed, and
report its misfit (compare with the same run at --n-beta 0).

Usage (from the repository root, JAX python, with the FoKL fork installed: pip install -e FoKL-GPy-Derek, branch
modular-refactor):
  $JPY -u saltdb/electrochem/fit_elt_dshape.py "runs/RUN-A/..._interrupts.csv.gz" --pulses 1-5 \
      --first-fit logs/fit_run_a_p1_655.csv --table logs/act_table.npz --T-C 655 \
      --x-b 0.44 --c-T 3.0e4 --area 30e-4 --n-beta 3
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
    ap.add_argument("--pulses", default="1-5")
    ap.add_argument("--first-fit", required=True, help="CSV with the pulse-1 fit (D_eff, delta_m, t_al)")
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--area", type=float, required=True, help="m^2")
    ap.add_argument("--T-C", type=float, required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--table-T", type=float)
    ap.add_argument("--x-b", type=float, required=True)
    ap.add_argument("--c-T", type=float, required=True, help="mol/m^3")
    ap.add_argument("--n-beta", type=int, default=3, help="number of FoKL basis terms (0 = constant D)")
    ap.add_argument("--beta-sd", type=float, default=1.0, help="prior sd of each b_n (GP prior); 0 = no prior")
    ap.add_argument("--x-domain", default="0.37,0.50", help="x range mapped to u in [0, 1] (g constant outside)")
    ap.add_argument("--asymmetric", action="store_true", help="delta_c and delta_a per pulse")
    ap.add_argument("--holdout", type=int, help="pulse left out of the shared fit and predicted")
    ap.add_argument("--kernel", choices=["bernoulli", "cubic"], default="bernoulli", help="FoKL basis")
    ap.add_argument("--t-start", type=float, default=0.05)
    ap.add_argument("--bin", type=int, default=25)
    ap.add_argument("--n-z", type=int, default=41)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)

    P1 = pd.read_csv(a.first_fit).set_index("pulse").loc[a.first]
    D_eff1 = float(P1["D_eff"] if "D_eff" in P1 else P1["D_eff_shared"])
    delta1, t_al = float(P1["delta_m"]), float(P1["t_al"])

    d = pd.read_csv(a.file)
    pulses_all = parse_pulses(a.pulses)
    wins = {}
    for k in pulses_all:
        g = d[d.pulse == k]
        w = window_arrays(g, a.area, a.t_start, a.bin)
        w["eta0"], _ = sqrt_t_eta(g, 0.1, 0.5)
        w["R_sqrt"] = (w["V_on"] - w["eta0"]) / w["I_on"]
        wins[k] = w
    fit_pulses = [k for k in pulses_all if k != a.holdout]

    import jax.numpy as jnp  # noqa: E402
    import transient_fit as TF  # noqa: E402
    from scipy.optimize import least_squares  # noqa: E402
    E = TF.E

    Tt = a.table_T if a.table_T is not None else a.T_C
    xk, gk = E.load_gamma(a.table, Tt, 0)
    thermo = E.JaxThermo(xk, gk)
    phi = lambda x: np.asarray(thermo.phi(jnp.asarray(x)))
    xd_lo, xd_hi = (float(v) for v in a.x_domain.split(","))
    ds = None
    if a.n_beta > 0:
        kernel = {"bernoulli": "Bernoulli Polynomials", "cubic": "Cubic Splines"}[a.kernel]
        grid = np.linspace(float(phi(xk[0])), float(phi(xk[-1])), 1601)
        ds = E.FoKLTransport(a.n_beta, float(phi(xd_lo)), float(phi(xd_hi)), grid, kernel=kernel)
    nb, L, n = a.n_beta, (2 if a.asymmetric else 1), len(fit_pulses)
    t_end = max(w["t_end"] for w in wins.values()) + 1.0
    model = TF.TransientModel(xk, gk, T_C=a.T_C, x_b=a.x_b, area=a.area, c_T=a.c_T, t_al=t_al, n_z=a.n_z,
                              t_end=t_end, offset=False, asymmetric=a.asymmetric, transport=ds)
    iw = {k: TF.InterruptWindow(t=w["t"], V=w["V"], V_on=w["V_on"], i_on=w["i_on"], T_C=a.T_C, x_b=a.x_b,
                                area=a.area, name=f"pulse {k}") for k, w in wins.items()}
    print(f"t_Al {t_al:.4f} (fixed); D(Phi): {nb} FoKL {a.kernel} terms over x {xd_lo}-{xd_hi}, prior sd {a.beta_sd}; "
          f"layers {'asymmetric' if a.asymmetric else 'symmetric'}; pulses {fit_pulses}"
          + (f", holdout {a.holdout}" if a.holdout else ""))

    fails = [0]

    def relax(D_eff, beta, dl, k):
        th = {"R": 0.1, "D_eff": D_eff}
        th.update({f"b{j + 1}": float(beta[j]) for j in range(nb)})
        if L == 2:
            th["delta_c"], th["delta_a"] = dl[0], dl[1]
        else:
            th["delta"] = dl[0]
        try:
            return model.predict(th, iw[k])[1:]
        except Exception:
            fails[0] += 1
            return np.full(len(wins[k]["t"]), 10.0)

    # z = [log(D_eff/1e-9), b_1..b_nb, log(delta/1e-3) x (n*L), V0/1e-3 x n]
    def unpack(z):
        return (1e-9 * np.exp(z[0]), z[1:1 + nb], 1e-3 * np.exp(z[1 + nb:1 + nb + n * L]).reshape(n, L),
                1e-3 * z[1 + nb + n * L:])

    cache = {}

    def base(z):
        key = z.tobytes()
        if key not in cache:
            cache.clear()
            D, b, dl, _ = unpack(z)
            cache[key] = [relax(D, b, dl[j], k) for j, k in enumerate(fit_pulses)]
        return cache[key]

    prior = a.beta_sd > 0 and nb > 0

    def resid(z):
        _, b, _, V0 = unpack(z)
        m = base(z)
        r = [(m[j] + V0[j] - wins[k]["V"]) / wins[k]["sigma"] for j, k in enumerate(fit_pulses)]
        if prior:
            r.append(np.asarray(b) / a.beta_sd)
        return np.concatenate(r)

    h = 1e-5

    def jac(z):
        D, b, dl, _ = unpack(z)
        m = base(z)
        sizes = [len(wins[k]["t"]) for k in fit_pulses]
        J = np.zeros((sum(sizes) + (nb if prior else 0), z.size))
        row = 0
        for j, k in enumerate(fit_pulses):
            s, sg = sizes[j], wins[k]["sigma"]
            J[row:row + s, 0] = (relax(1e-9 * np.exp(z[0] + h), b, dl[j], k) - m[j]) / h / sg
            for q in range(nb):
                bp = np.array(b, float); bp[q] += h
                J[row:row + s, 1 + q] = (relax(D, bp, dl[j], k) - m[j]) / h / sg
            for l in range(L):
                dp = dl[j].copy(); dp[l] *= np.exp(h)
                J[row:row + s, 1 + nb + j * L + l] = (relax(D, b, dp, k) - m[j]) / h / sg
            J[row:row + s, 1 + nb + n * L + j] = 1e-3 / sg
            row += s
        if prior:
            for q in range(nb):
                J[row + q, 1 + q] = 1.0 / a.beta_sd
        return J

    d0 = [delta1] if L == 1 else [delta1 * 1.25, delta1 * 0.75]
    z0 = np.concatenate([[np.log(D_eff1 / 1e-9)], np.zeros(nb), np.tile(np.log(np.array(d0) / 1e-3), n),
                         [1e3 * float(np.median(wins[k]["V"][-20:])) for k in fit_pulses]])
    t0 = time.time()
    r = least_squares(resid, z0, jac=jac, x_scale="jac")
    D_eff, b, dl, V0 = unpack(r.x)
    ndata = sum(len(wins[k]["t"]) for k in fit_pulses)
    ssr_data = float(np.sum(r.fun[:ndata] ** 2))
    chi2 = ssr_data / (ndata - r.x.size)
    cov = np.linalg.pinv(r.jac.T @ r.jac) * chi2
    sd = np.sqrt(np.diag(cov))
    D_al0 = D_eff / (1 - t_al)
    print(f"\n{r.nfev} evaluations, {time.time() - t0:.0f} s, {fails[0]} rejected trial solves; {r.message}")
    print(f"data: sum of squares {ssr_data:.1f} over {ndata} points, {r.x.size} parameters, reduced chi^2 {chi2:.1f}")
    print(f"D_Al,0 {D_al0:.4g} m2/s (+-{100 * sd[0]:.1f}%)" + "".join(f"   b{q + 1} {b[q]:+.3f} +- {sd[1 + q]:.3f}" for q in range(nb)))

    # D(x) and its band (linearised; log D is linear in z0 and the b's)
    xs = np.round(np.arange(0.36, 0.5001, 0.01), 3)
    if nb:
        Bx = ds.design(phi(xs))
    else:
        Bx = np.zeros((len(xs), 0))
    G = np.hstack([np.ones((len(xs), 1)), Bx])
    logD = np.log(D_al0) + Bx @ np.asarray(b, float)
    var = np.einsum("ij,jk,ik->i", G, cov[:1 + nb, :1 + nb], G)
    print(f"\n{'x':>6s} {'D_Al (m2/s)':>12s} {'D/D(x_b)':>9s} {'68% band':>17s}")
    Dxb = np.exp(np.log(D_al0) + (float(ds.design(phi(a.x_b))[0] @ np.asarray(b, float)) if nb else 0.0))
    for x_, lD, v in zip(xs, logD, var):
        s_ = np.sqrt(max(v, 0))
        print(f"{x_:6.2f} {np.exp(lD):12.4g} {np.exp(lD) / Dxb:9.3f}   {np.exp(lD - s_) / Dxb:6.3f}-{np.exp(lD + s_) / Dxb:6.3f}")

    # surfaces, per pulse
    def psi_of(xv):
        if not nb:
            return phi(xv)
        th = {f"b{q + 1}": float(b[q]) for q in range(nb)}
        return np.interp(phi(xv), np.asarray(ds.psi_grid), np.asarray(ds.psi(th)))

    def x_of_psi(pv):
        if not nb:
            pv_phi = pv
        else:
            th = {f"b{q + 1}": float(b[q]) for q in range(nb)}
            pv_phi = np.interp(pv, np.asarray(ds.psi(th)), np.asarray(ds.psi_grid))
        return float(thermo.phi_inv(jnp.asarray(pv_phi), a.x_b))

    rows, curves = [], {}
    pb = psi_of(a.x_b)
    print(f"\n{'pulse':>5s} {'i A/cm2':>8s} {'d_c um':>7s} {'d_a um':>7s} {'x_c':>6s} {'x_a':>6s} {'V0 mV':>6s} {'rms mV':>7s}")
    m_all = base(r.x)
    for j, k in enumerate(fit_pulses):
        w = wins[k]
        dc, da = dl[j][0], dl[j][-1]
        x_c = x_of_psi(pb - w["i_on"] * dc / (3 * F * a.c_T * D_al0))
        x_a = x_of_psi(pb + w["i_on"] * da / (3 * F * a.c_T * D_al0))
        rms = 1e3 * float(np.sqrt(np.mean((m_all[j] + V0[j] - w["V"]) ** 2)))
        print(f"{k:5d} {w['i_on'] / 1e4:8.3f} {1e6 * dc:7.1f} {1e6 * da:7.1f} {x_c:6.3f} {x_a:6.3f} {1e3 * V0[j]:6.2f} {rms:7.2f}")
        rows.append(dict(pulse=k, i_A_cm2=w["i_on"] / 1e4, delta_c_m=dc, delta_a_m=da, x_c=x_c, x_a=x_a, V0=V0[j],
                         rms_mV=rms, R_ohm_sqrt=w["R_sqrt"]))
        curves[f"p{k}_t"], curves[f"p{k}_V"], curves[f"p{k}_model"] = w["t"], w["V"], m_all[j] + V0[j]
        curves[f"p{k}_info"] = np.array([w["i_on"] / 1e4, dc, da, V0[j], w["R_sqrt"], w["eta0"], w["V_on"], w["I_on"]])

    if a.holdout:
        k = a.holdout
        w = wins[k]

        def res_h(zh):
            dd = 1e-3 * np.exp(zh[0])
            return (relax(D_eff, b, [dd, dd] if L == 2 else [dd], k) + 1e-3 * zh[1] - w["V"]) / w["sigma"]

        rh = least_squares(res_h, np.array([np.log(delta1 / 1e-3), 1e3 * float(np.median(w["V"][-20:]))]),
                           diff_step=1e-6, x_scale="jac")
        rms_h = 1e3 * w["sigma"] * float(np.sqrt(np.mean(rh.fun ** 2)))
        print(f"\nholdout pulse {k}: shared D(Phi) fixed, delta and V0 refitted -> rms {rms_h:.2f} mV "
              f"(delta {1e6 * 1e-3 * np.exp(rh.x[0]):.1f} um)")
        rows.append(dict(pulse=k, holdout=True, rms_mV=rms_h, delta_c_m=1e-3 * np.exp(rh.x[0])))

    stem = os.path.splitext(os.path.splitext(a.file)[0])[0]
    tag = f"_dshape_n{nb}" + ("_asym" if a.asymmetric else "") + (f"_ho{a.holdout}" if a.holdout else "") + a.tag
    out = pd.DataFrame(rows)
    out["D_Al0"], out["n_beta"], out["chi2_red"], out["ssr"], out["n_par"] = D_al0, nb, chi2, ssr_data, r.x.size
    out["beta0_lnD"], out["kernel"] = np.log(D_al0), a.kernel
    for q in range(nb):
        out[f"b{q + 1}"], out[f"b{q + 1}_sd"] = b[q], sd[1 + q]
    out.to_csv(stem + tag + ".csv", index=False, float_format="%.6g")
    pd.DataFrame({"x": xs, "D_Al": np.exp(logD), "logD_sd": np.sqrt(np.maximum(var, 0))}).to_csv(
        stem + tag + "_Dx.csv", index=False, float_format="%.6g")
    np.savez_compressed(stem + tag + "_curves.npz", **curves)
    if nb:
        ds.spec.save(stem + tag + "_spec.json")
    print(f"\nwrote {stem}{tag}.csv, _Dx.csv, _curves.npz" + (", _spec.json" if nb else ""))


if __name__ == "__main__":
    main()
