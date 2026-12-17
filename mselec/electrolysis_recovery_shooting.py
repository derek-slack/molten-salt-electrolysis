"""Can R, D_eff and delta be recovered from one noisy current interrupt?  (single shooting)

Simulates an interrupt with known parameters (forward solve, the same model as electrolysis_interrupt.py, lumped
mode: t_Al fixed), adds Gaussian noise to the voltage, and fits the three parameters back by least squares, solving
the model forward for every trial parameter set. Fitting only the parameters isolates identifiability from the
collocation optimizer's conditioning.

For each noise realization it prints the estimates, their 1-sd uncertainty from the Gauss-Newton covariance, how many
standard deviations each estimate is from the truth, and the correlation between the (log) parameters. Recovery
"works" if the errors are within about 2 sd and the correlations are not close to +-1.

Usage:
  python examples_new_method/electrolysis_recovery_shooting.py
  python examples_new_method/electrolysis_recovery_shooting.py --seeds 5 --sigma 5e-4 --i-on 100
"""

import argparse
import os
import sys
import time

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

from mselec import electrolysis_interrupt as E  # noqa: E402
from simul_solve.forward import ForwardSolver  # noqa: E402
from simul_solve.PhysicalNetwork import Solver

NAMES = ["R", "D_eff", "delta"]
SCALE = np.array([0.1, 1e-9, 1e-3])


class BuildArgs:
    asymmetric = False
    offset = False
    free_R = False
    mode = "lumped"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3, help="number of noise realizations")
    ap.add_argument("--sigma", type=float, default=2e-4, help="voltage noise sd (V)")
    ap.add_argument("--hz", type=float, default=100.0, help="sampling rate after the interrupt")
    ap.add_argument("--t-end", type=float, default=120.0, help="length of the relaxation window (s)")
    ap.add_argument("--i-on", type=float, default=200.0, help="current density before the interrupt (A/m^2)")
    ap.add_argument("--t-al", type=float, default=0.28)
    ap.add_argument("--gamma", type=float, default=7.9, help="constant Gamma (use --table for the real one)")
    ap.add_argument("--table", help="activity table .npz")
    ap.add_argument("--T-C", type=float, default=646.0)
    ap.add_argument("--n-z", type=int, default=41)
    ap.add_argument("--state-scale", type=float, default=1e-3, help="composition scale of the states (as electrolysis_interrupt)")
    ap.add_argument("--truth", default="0.068,0.72e-9,1e-3", help="R, D_eff, delta")
    ap.add_argument("--guess", default="0.09,0.45e-9,0.7e-3", help="R, D_eff, delta")
    a = ap.parse_args(argv)

    if a.table:
        xk, gk = E.load_gamma(a.table, a.T_C, 0)
    else:
        xk = np.linspace(0.25, 0.62, 400)
        gk = np.full_like(xk, a.gamma)
    cell = E.Cell(E.JaxThermo(xk, gk), a.n_z)
    consts = {"x_b": 0.47, "T": a.T_C + 273.15, "c_T": 3e4, "k_cell": 10.0, "R_leads": 0.05, "i_on": a.i_on,
              "area": 1e-3, "t_fixed": a.t_al, "S": a.state_scale}
    t_nodes = np.concatenate([[0.0], np.geomspace(5e-3, a.t_end, 120)])
    net = E.build(cell, t_nodes, consts, BuildArgs)
    t_obs = np.arange(1.0 / a.hz, a.t_end, 1.0 / a.hz)
    t_all = np.concatenate([[0.0], t_obs])
    fs = ForwardSolver(net, rtol=1e-7, atol=1e-10)   # as transient_fit; the states are scaled by S

    @jax.jit
    def model(theta):
        X = fs.solve(theta, t_eval=t_all)
        p = net._theta_full(theta)
        return jnp.concatenate([E.v_on(cell, {k: v[:1] for k, v in X.items()}, p), E.v_off(cell, X, p)[1:]])

    truth = dict(zip(NAMES, (float(v) for v in a.truth.split(","))))
    guess = dict(zip(NAMES, (float(v) for v in a.guess.split(","))))
    t0 = time.time()
    V_true = np.asarray(model({k: jnp.asarray(v) for k, v in truth.items()}))
    k20 = int(np.argmin(np.abs(t_obs - 20.0))) + 1
    print(f"forward solve incl. compile: {time.time() - t0:.1f} s on {jax.devices()[0].platform}")
    print(f"V_on = {V_true[0]:.5f} V, eta_tot(0+) = {1e3 * V_true[1]:.3f} mV, eta at 20 s = {1e3 * V_true[k20]:.3f} mV, "
          f"noise sd = {1e3 * a.sigma:.3f} mV, {t_obs.size} samples")

    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        V_obs = V_true + rng.normal(0.0, a.sigma, V_true.size)

        def resid(z):
            th = {n: jnp.asarray(SCALE[i] * np.exp(z[i])) for i, n in enumerate(NAMES)}
            return (np.asarray(model(th)) - V_obs) / a.sigma

        z0 = np.log(np.array([guess[n] for n in NAMES]) / SCALE)
        t1 = time.time()
        r = least_squares(resid, z0, diff_step=1e-6)
        est = SCALE * np.exp(r.x)
        chi2 = 2 * r.cost / (r.fun.size - len(NAMES))
        cov = np.linalg.inv(r.jac.T @ r.jac) * chi2          # covariance of the log-parameters
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd)
        print(f"\nseed {seed}: {r.nfev} forward solves, {time.time() - t1:.1f} s, reduced chi^2 {chi2:.3f} "
              f"({r.message})")
        for i, n in enumerate(NAMES):
            print(f"  {n:6s} est {est[i]:.5g}  truth {truth[n]:.5g}  rel. err {est[i] / truth[n] - 1:+.2e}  "
                  f"1-sd {sd[i]:.1e}  err/sd {np.log(est[i] / truth[n]) / sd[i]:+.2f}")
        print("  correlation (log R, log D_eff, log delta):\n" + np.array2string(corr, precision=3))


if __name__ == "__main__":
    main()
