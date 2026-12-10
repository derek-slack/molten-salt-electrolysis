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

# CPU, one thread per process, before JAX is imported (here and in the spawned workers, which inherit the
# environment). The solves are small stiff systems with many short steps: faster on CPU than GPU, and each JAX
# process on the GPU would try to reserve most of its memory. Override with JAX_PLATFORMS=cuda if wanted.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_elt import F, parse_pulses, window_arrays  # noqa: E402
from fit_elt_joint import sqrt_t_eta  # noqa: E402

# ------------------------------------------------------------------------------------------- parallel forward solves
# Each forward solve is single-threaded and independent of the others, so the per-pulse solves of a residual and the
# finite-difference columns of the Jacobian run in a pool of worker processes. Each worker builds (and compiles) its
# own model once, in _worker_init. Spawned, not forked: JAX is not fork-safe.
_W = {}


def _worker_init(cfg):
    import transient_fit as TF
    E = TF.E
    ds = None
    if cfg["nb"]:
        ds = E.FoKLTransport(cfg["nb"], cfg["phi_lo"], cfg["phi_hi"], cfg["grid"], kernel=cfg["kernel"])
    _W["model"] = TF.TransientModel(cfg["xk"], cfg["gk"], T_C=cfg["T_C"], x_b=cfg["x_b"], area=cfg["area"],
                                    c_T=cfg["c_T"], t_al=cfg["t_al"], n_z=cfg["n_z"], t_end=cfg["t_end"],
                                    offset=False, asymmetric=cfg["L"] == 2, transport=ds,
                                    porous=E.PorousLayer(cfg["porous"]) if cfg.get("porous") else None)
    _W["iw"] = {k: TF.InterruptWindow(t=w[0], V=w[1], V_on=w[2], i_on=w[3], T_C=cfg["T_C"], x_b=cfg["x_b"],
                                      area=cfg["area"], name=f"pulse {k}") for k, w in cfg["wins"].items()}
    _W["nb"], _W["L"] = cfg["nb"], cfg["L"]


def _relax(task):
    """One forward solve: V(t) after the interrupt for pulse k. None if the solve failed."""
    D_eff, beta, dl, k, pp = task
    th = {"R": 0.1, "D_eff": D_eff}
    if pp is not None:
        th["L_p"], th["f_p"] = float(pp[0]), float(pp[1])
    th.update({f"b{j + 1}": float(beta[j]) for j in range(_W["nb"])})
    if _W["L"] == 2:
        th["delta_c"], th["delta_a"] = dl[0], dl[1]
    else:
        th["delta"] = dl[0]
    try:
        return _W["model"].predict(th, _W["iw"][k])[1:]
    except Exception:
        return None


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
    ap.add_argument("--holdout", help="pulse(s) left out of the shared fit and predicted, e.g. 5 or 5-6 or 5,7")
    ap.add_argument("--kernel", choices=["bernoulli", "cubic"], default="bernoulli", help="FoKL basis")
    ap.add_argument("--t-start", type=float, default=0.05)
    ap.add_argument("--bin", type=int, default=25)
    ap.add_argument("--n-z", type=int, default=41)
    ap.add_argument("--tag", default="")
    ap.add_argument("--init", help="CSV from an earlier fit_elt_dshape run (e.g. the --n-beta 0 one): start from its "
                                   "D_Al0, per-pulse delta and V0 (and b_n where it has them)")
    ap.add_argument("--fix-D", type=float, help="hold D_Al,0 at this value (m2/s) instead of fitting it (profile scans)")
    ap.add_argument("--fast", choices=["shared", "per-pulse"],
                    help="add a fast relaxation A_k exp(-t/tau_f) to every pulse, tau_f shared: 'shared' A_k = R_f i_k "
                         "(R_f in V per A/cm2), 'per-pulse' A_k free (tests proportionality to current)")
    ap.add_argument("--porous", choices=["both", "cathode", "anode"],
                    help="a thin layer of slower diffusion at the electrode(s): thickness L_p and D factor f_p, shared "
                         "by all pulses (replaces --fast; use --n-z >= 121)")
    ap.add_argument("--sigma-scale", help="multiply every pulse's sigma by this, or 'auto' = sqrt(reduced chi^2) of the "
                                          "--init fit, so the b_n prior is weighed against realistic errors")
    ap.add_argument("--workers", type=int, help="parallel forward solves (default: one per Jacobian solve, max 12; "
                                                "each worker uses one core and ~2 GB)")
    a = ap.parse_args(argv)
    if a.porous and a.fast:
        ap.error("--porous and --fast are alternative descriptions of the fast relaxation: use one")
    if a.porous and a.n_z < 101:
        print(f"--porous: n_z raised from {a.n_z} to 121 to resolve a ~20 um layer", flush=True)
        a.n_z = 121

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
    holdouts = parse_pulses(a.holdout) if a.holdout else []
    if set(holdouts) - set(pulses_all):
        ap.error(f"--holdout {a.holdout} must be within --pulses {a.pulses}")
    fit_pulses = [k for k in pulses_all if k not in holdouts]
    if a.sigma_scale:
        if a.sigma_scale == "auto":
            if not a.init:
                ap.error("--sigma-scale auto needs --init (it uses that fit's reduced chi^2)")
            sc = float(np.sqrt(pd.read_csv(a.init)["chi2_red"].iloc[0]))
        else:
            sc = float(a.sigma_scale)
        for w in wins.values():
            w["sigma"] = w["sigma"] * sc
        print(f"sigma scaled by {sc:.3g} (reduced chi^2 below is relative to the scaled sigma)", flush=True)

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
    cfg = dict(xk=xk, gk=gk, T_C=a.T_C, x_b=a.x_b, area=a.area, c_T=a.c_T, t_al=t_al, n_z=a.n_z, t_end=t_end, L=L,
               nb=nb, porous=a.porous, phi_lo=ds.phi_lo if ds else None, phi_hi=ds.phi_hi if ds else None,
               grid=np.asarray(ds.psi_grid) if ds else None, kernel=ds.spec.kernel if ds else None,
               wins={k: (w["t"], w["V"], w["V_on"], w["i_on"]) for k, w in wins.items()})
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    n_workers = a.workers or min(n * (1 + nb + L), 12, max(1, (os.cpu_count() or 2) - 2))
    pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn"),
                               initializer=_worker_init, initargs=(cfg,))
    print(f"{n_workers} worker processes (each compiles the model once at its first solve)", flush=True)
    print(f"t_Al {t_al:.4f} (fixed); D(Phi): {nb} FoKL {a.kernel} terms over x {xd_lo}-{xd_hi}, prior sd {a.beta_sd}; "
          f"layers {'asymmetric' if a.asymmetric else 'symmetric'}; pulses {fit_pulses}"
          + (f", holdout {a.holdout}" if a.holdout else ""))

    fails = [0]
    jac_zero = [0]

    def run(tasks, raw=False):
        """Forward solves in parallel. raw: failed solves are returned as None. Otherwise a failed solve becomes a
        large residual (10 V), so the optimizer backs off; that is for residuals only, never for Jacobian columns."""
        out = []
        for tk, m in zip(tasks, pool.map(_relax, tasks, chunksize=1)):
            k = tk[3]
            if m is None:
                fails[0] += 1
                if not raw:
                    m = np.full(len(wins[k]["t"]), 10.0)
            out.append(m)
        return out

    def relax(D_eff, beta, dl, k, pp=None):
        return run([(D_eff, beta, dl, k, pp)])[0]

    # z = [log(D_eff/1e-9), b_1..b_nb, log(delta/1e-3) x (n*L), V0/1e-3 x n, fast...]
    #   fast 'shared': [R_f (V per A/cm2), log(tau_f/s)];  'per-pulse': [A_k/1e-3 x n, log(tau_f/s)]
    iV0 = 1 + nb + n * L
    iF = iV0 + n
    nF = {None: 0, "shared": 2, "per-pulse": n + 1}[a.fast]
    iP = iF + nF  # porous layer: [log(L_p/1e-5), log(f_p/0.1)]

    def por(z, dL=0.0, df=0.0):
        return None if not a.porous else (1e-5 * np.exp(z[iP] + dL), 0.1 * np.exp(z[iP + 1] + df))

    def unpack(z):
        return (1e-9 * np.exp(z[0]), z[1:1 + nb], 1e-3 * np.exp(z[1 + nb:iV0]).reshape(n, L), 1e-3 * z[iV0:iF])

    def fast_amp(z, j, k):
        if a.fast == "shared":
            return z[iF] * wins[k]["i_on"] / 1e4
        return 1e-3 * z[iF + j]

    def fast_term(z, j, k, t=None):
        """V_fast(t) for pulse k (index j); zero without --fast."""
        t = wins[k]["t"] if t is None else t
        if not a.fast:
            return np.zeros_like(t)
        return fast_amp(z, j, k) * np.exp(-t / np.exp(z[-1]))

    cache = {}

    def base(z):
        key = z.tobytes()
        if key not in cache:
            cache.clear()
            D, b, dl, _ = unpack(z)
            cache[key] = run([(D, b, dl[j], k, por(z)) for j, k in enumerate(fit_pulses)])
        return cache[key]

    prior = a.beta_sd > 0 and nb > 0

    def resid(z):
        _, b, _, V0 = unpack(z)
        m = base(z)
        r = [(m[j] + V0[j] + fast_term(z, j, k) - wins[k]["V"]) / wins[k]["sigma"] for j, k in enumerate(fit_pulses)]
        if prior:
            r.append(np.asarray(b) / a.beta_sd)
        return np.concatenate(r)

    h = 1e-5

    def jac(z):
        D, b, dl, _ = unpack(z)
        m = base(z)
        sizes = [len(wins[k]["t"]) for k in fit_pulses]
        J = np.zeros((sum(sizes) + (nb if prior else 0), z.size))
        def fd_tasks(sgn):  # every finite-difference solve of this Jacobian (step sgn*h), submitted together
            tasks, where = [], []
            for j, k in enumerate(fit_pulses):
                if a.fix_D is None:
                    tasks.append((1e-9 * np.exp(z[0] + sgn * h), b, dl[j], k, por(z))); where.append((j, 0))
                for q in range(nb):
                    bp = np.array(b, float); bp[q] += sgn * h
                    tasks.append((D, bp, dl[j], k, por(z))); where.append((j, 1 + q))
                for l in range(L):
                    dp = dl[j].copy(); dp[l] *= np.exp(sgn * h)
                    tasks.append((D, b, dp, k, por(z))); where.append((j, 1 + nb + j * L + l))
                if a.porous:
                    tasks.append((D, b, dl[j], k, por(z, dL=sgn * h))); where.append((j, iP))
                    tasks.append((D, b, dl[j], k, por(z, df=sgn * h))); where.append((j, iP + 1))
            return tasks, where

        offs = np.concatenate([[0], np.cumsum(sizes)])
        tasks, where = fd_tasks(+1)
        res = run(tasks, raw=True)
        bad = [i for i, v in enumerate(res) if v is None]
        if bad:  # retry the failed columns with the step reversed
            tb, _ = fd_tasks(-1)
            for i, v in zip(bad, run([tb[i] for i in bad], raw=True)):
                res[i] = None if v is None else (-1, v)
        for i, ((j, col), v) in enumerate(zip(where, res)):
            k = fit_pulses[j]
            if v is None:  # failed both ways: no information on this column from this pulse
                jac_zero[0] += 1
                continue
            sgn, mv = v if isinstance(v, tuple) else (1, v)
            J[offs[j]:offs[j + 1], col] = (mv - m[j]) / (sgn * h) / wins[k]["sigma"]
        row = int(offs[-1])
        for j, k in enumerate(fit_pulses):
            J[offs[j]:offs[j + 1], iV0 + j] = 1e-3 / wins[k]["sigma"]
            if a.fast:  # analytic columns of the fast term
                t, sg, tau = wins[k]["t"], wins[k]["sigma"], np.exp(z[-1])
                e = np.exp(-t / tau)
                col = iF if a.fast == "shared" else iF + j
                scale = wins[k]["i_on"] / 1e4 if a.fast == "shared" else 1e-3
                J[offs[j]:offs[j + 1], col] = scale * e / sg
                J[offs[j]:offs[j + 1], -1] = fast_amp(z, j, k) * e * (t / tau) / sg
        if prior:
            for q in range(nb):
                J[row + q, 1 + q] = 1.0 / a.beta_sd
        return J

    d0 = [delta1] if L == 1 else [delta1 * 1.25, delta1 * 0.75]
    z0 = np.concatenate([[np.log(D_eff1 / 1e-9)], np.zeros(nb), np.tile(np.log(np.array(d0) / 1e-3), n),
                         [1e3 * float(np.median(wins[k]["V"][-20:])) for k in fit_pulses],
                         {None: [], "shared": [0.2, np.log(0.5)],
                          "per-pulse": [1e3 * 0.2 * wins[k]["i_on"] / 1e4 for k in fit_pulses] + [np.log(0.5)]}[a.fast],
                         [np.log(2.0), np.log(2.0)] if a.porous else []])  # porous start: 20 um, f 0.2
    if a.init:
        P0 = pd.read_csv(a.init)
        if "holdout" in P0:
            P0 = P0[P0["holdout"] != True]  # noqa: E712
        P0 = P0.set_index("pulse")
        z0[0] = np.log(float(P0["D_Al0"].iloc[0]) * (1 - t_al) / 1e-9)
        for q in range(nb):
            if f"b{q + 1}" in P0:
                z0[1 + q] = float(P0[f"b{q + 1}"].iloc[0])
        for j, k in enumerate(fit_pulses):
            if k in P0.index:
                dk = [P0.loc[k, "delta_c_m"]] if L == 1 else [P0.loc[k, "delta_c_m"], P0.loc[k, "delta_a_m"]]
                z0[1 + nb + j * L:1 + nb + (j + 1) * L] = np.log(np.asarray(dk, float) / 1e-3)
                z0[iV0 + j] = 1e3 * float(P0.loc[k, "V0"])
        print(f"starting from {a.init}", flush=True)
    if a.fix_D is not None:
        z0[0] = np.log(a.fix_D * (1 - t_al) / 1e-9)
        print(f"D_Al,0 held at {a.fix_D:.3g} m2/s", flush=True)
    free = np.ones(z0.size, bool)
    free[0] = a.fix_D is None

    def full(zf):
        z = z0.copy()
        z[free] = zf
        return z
    t0 = time.time()
    r = least_squares(lambda zf: resid(full(zf)), z0[free], jac=lambda zf: jac(full(zf))[:, free], x_scale="jac",
                      verbose=2)
    Jf = np.zeros((r.jac.shape[0], z0.size))
    Jf[:, free] = r.jac
    r.x, r.jac = full(r.x), Jf
    D_eff, b, dl, V0 = unpack(r.x)
    ndata = sum(len(wins[k]["t"]) for k in fit_pulses)
    ssr_data = float(np.sum(r.fun[:ndata] ** 2))
    chi2 = ssr_data / (ndata - int(free.sum()))
    cov = np.linalg.pinv(r.jac.T @ r.jac) * chi2
    sd = np.sqrt(np.diag(cov))
    D_al0 = D_eff / (1 - t_al)
    print(f"\n{r.nfev} evaluations, {time.time() - t0:.0f} s, {fails[0]} failed solves "
          f"({jac_zero[0]} Jacobian entries left at zero after failing both ways); {r.message}")
    print(f"data: sum of squares {ssr_data:.1f} over {ndata} points, {int(free.sum())} parameters, reduced chi^2 {chi2:.1f}")
    if a.fast == "shared":
        print(f"fast term: R_f {1e3 * r.x[iF]:.1f} mV per A/cm2 (+-{1e3 * sd[iF]:.1f}), tau_f {np.exp(r.x[-1]):.3g} s "
              f"(+-{100 * sd[-1]:.0f}%)")
    elif a.fast == "per-pulse":
        print("fast term: tau_f {:.3g} s (+-{:.0f}%); A_k/i_k (mV per A/cm2): ".format(np.exp(r.x[-1]), 100 * sd[-1])
              + ", ".join(f"p{k} {r.x[iF + j] / (wins[k]['i_on'] / 1e4):.0f}" for j, k in enumerate(fit_pulses)))
    if a.porous:
        Lp, fp = 1e-5 * np.exp(r.x[iP]), 0.1 * np.exp(r.x[iP + 1])
        print(f"porous layer ({a.porous}): L_p {1e6 * Lp:.1f} um (+-{100 * sd[iP]:.0f}%), f_p {fp:.3f} "
              f"(+-{100 * sd[iP + 1]:.0f}%) -> adds L_p (1/f_p - 1) = {1e6 * Lp * (1 / fp - 1):.0f} um to delta_eff")
    print(f"D_Al,0 {D_al0:.4g} m2/s " + ("(held)" if a.fix_D is not None else f"(+-{100 * sd[0]:.1f}%)") + "".join(f"   b{q + 1} {b[q]:+.3f} +- {sd[1 + q]:.3f}" for q in range(nb)))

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

    def deff(d, side):
        if not a.porous or not (a.porous == "both" or a.porous == side):
            return d
        Lp_, fp_ = por(r.x)
        return d + Lp_ * (1 / fp_ - 1)

    rows, curves = [], {}
    pb = psi_of(a.x_b)
    print(f"\n{'pulse':>5s} {'i A/cm2':>8s} {'d_c um':>7s} {'d_a um':>7s} {'x_c':>6s} {'x_a':>6s} {'V0 mV':>6s} {'rms mV':>7s}")
    m_all = base(r.x)
    for j, k in enumerate(fit_pulses):
        w = wins[k]
        dc, da = dl[j][0], dl[j][-1]
        dc_eff, da_eff = deff(dc, "cathode"), deff(da, "anode")  # steady transport resistance incl. a porous layer
        x_c = x_of_psi(pb - w["i_on"] * dc_eff / (3 * F * a.c_T * D_al0))
        x_a = x_of_psi(pb + w["i_on"] * da_eff / (3 * F * a.c_T * D_al0))
        fj = fast_term(r.x, j, k)
        rms = 1e3 * float(np.sqrt(np.mean((m_all[j] + V0[j] + fj - w["V"]) ** 2)))
        print(f"{k:5d} {w['i_on'] / 1e4:8.3f} {1e6 * dc:7.1f} {1e6 * da:7.1f} {x_c:6.3f} {x_a:6.3f} {1e3 * V0[j]:6.2f} {rms:7.2f}")
        rows.append(dict(pulse=k, i_A_cm2=w["i_on"] / 1e4, delta_c_m=dc, delta_a_m=da, delta_c_eff_m=dc_eff,
                         delta_a_eff_m=da_eff, x_c=x_c, x_a=x_a, V0=V0[j],
                         rms_mV=rms, R_ohm_sqrt=w["R_sqrt"], A_fast=fast_amp(r.x, j, k) if a.fast else 0.0))
        curves[f"p{k}_t"], curves[f"p{k}_V"], curves[f"p{k}_model"] = w["t"], w["V"], m_all[j] + V0[j] + fj
        curves[f"p{k}_info"] = np.array([w["i_on"] / 1e4, dc, da, V0[j], w["R_sqrt"], w["eta0"], w["V_on"], w["I_on"]])

    for k in holdouts:
        w = wins[k]

        tau_f = np.exp(r.x[-1]) if a.fast else 1.0

        def res_h(zh):  # zh = [log(delta/1e-3) x L, V0/1e-3, (A/1e-3 if per-pulse fast)]; shared parameters fixed
            dd = 1e-3 * np.exp(zh[:L])
            fh = 0.0
            if a.fast == "shared":
                fh = r.x[iF] * w["i_on"] / 1e4 * np.exp(-w["t"] / tau_f)
            elif a.fast == "per-pulse":
                fh = 1e-3 * zh[L + 1] * np.exp(-w["t"] / tau_f)
            return (relax(D_eff, b, list(dd), k, por(r.x)) + 1e-3 * zh[L] + fh - w["V"]) / w["sigma"]

        d_start = np.log(np.mean(dl, axis=0) / 1e-3)  # mean fitted delta(s) of the other pulses
        zh0 = np.concatenate([d_start, [1e3 * float(np.median(w["V"][-20:]))]]
                             + ([[float(np.mean(r.x[iF:iF + n]))]] if a.fast == "per-pulse" else []))
        rh = least_squares(res_h, zh0, diff_step=1e-6, x_scale="jac")
        rms_h = 1e3 * w["sigma"] * float(np.sqrt(np.mean(rh.fun ** 2)))
        dh = 1e-3 * np.exp(rh.x[:L])
        print(f"\nholdout pulse {k}: shared D(Phi) fixed, delta(s) and V0 refitted -> rms {rms_h:.2f} mV "
              f"(delta_c {1e6 * dh[0]:.1f} um, delta_a {1e6 * dh[-1]:.1f} um)")
        rows.append(dict(pulse=k, holdout=True, i_A_cm2=w["i_on"] / 1e4, rms_mV=rms_h, delta_c_m=dh[0],
                         delta_a_m=dh[-1], R_ohm_sqrt=w["R_sqrt"]))
        curves[f"p{k}_t"], curves[f"p{k}_V"] = w["t"], w["V"]
        curves[f"p{k}_model"] = w["V"] + w["sigma"] * rh.fun  # prediction with D(Phi) from the other pulses
        curves[f"p{k}_holdout"] = np.array([1.0])

    stem = os.path.splitext(os.path.splitext(a.file)[0])[0]
    tag = (f"_dshape_n{nb}" + ("_asym" if a.asymmetric else "") + (f"_D{a.fix_D:.0e}" if a.fix_D is not None else "")
           + ({"shared": "_fast", "per-pulse": "_fastpp"}[a.fast] if a.fast else "")
           + (f"_por{a.porous}" if a.porous else "")
           + ("_ho" + "-".join(map(str, holdouts)) if holdouts else "") + a.tag)
    out = pd.DataFrame(rows)
    out["D_Al0"], out["n_beta"], out["chi2_red"], out["ssr"], out["n_par"] = D_al0, nb, chi2, ssr_data, r.x.size
    out["beta0_lnD"], out["kernel"] = np.log(D_al0), a.kernel
    out["n_par"] = int(free.sum())
    if a.porous:
        out["L_p_m"], out["f_p"], out["porous_side"] = por(r.x)[0], por(r.x)[1], a.porous
    out["D_fixed"] = a.fix_D is not None
    if a.fast:
        out["tau_f"] = np.exp(r.x[-1])
        if a.fast == "shared":
            out["R_f_V_per_Acm2"] = r.x[iF]
    for q in range(nb):
        out[f"b{q + 1}"], out[f"b{q + 1}_sd"] = b[q], sd[1 + q]
    out.to_csv(stem + tag + ".csv", index=False, float_format="%.6g")
    pd.DataFrame({"x": xs, "D_Al": np.exp(logD), "logD_sd": np.sqrt(np.maximum(var, 0))}).to_csv(
        stem + tag + "_Dx.csv", index=False, float_format="%.6g")
    np.savez_compressed(stem + tag + "_curves.npz", **curves)
    if nb:
        ds.spec.save(stem + tag + "_spec.json")
    print(f"\nwrote {stem}{tag}.csv, _Dx.csv, _curves.npz" + (", _spec.json" if nb else ""))
    pool.shutdown()


if __name__ == "__main__":
    main()