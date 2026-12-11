"""Full-transient fit of one current interrupt (the method note's Section 6.2.2), by single shooting.

Pieces
  InterruptWindow   the data for one interrupt: relaxation samples after t*, the on-voltage, the current before t*
  TransientModel    the physics (from electrolysis_interrupt.py) plus a forward solver; predicts V_on and V(t)
  fit_window        least squares on the parameters, solving the model forward for every trial
  WindowFit         estimates, 1-sd uncertainties, correlations, reduced chi^2, residuals
  synthetic_window  a window simulated from known parameters plus noise (the toy problem)

Parameters (lumped mode): R (Ohm), D_eff = D_Al (1 - t_Al) (m^2/s), delta (m); t_Al fixed. Optional V0 (V).
All are fitted as logarithms except V0.

The toy problem (--synthetic) uses the same truth, guess, noise and seeds as electrolysis_recovery_shooting.py, so
its numbers should match that script's: a check that the restructuring changed nothing.

Usage (from the repository root):
  python saltdb/electrochem/transient_fit.py --synthetic
  python saltdb/electrochem/transient_fit.py --synthetic --seeds 30 --table logs/act_table.npz --T-C 650
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # electrolysis_interrupt.py sits alongside
import electrolysis_interrupt as E  # noqa: E402
from simul_solve.forward import ForwardSolver  # noqa: E402

# parameter -> (scale for the log transform, or None for a linear parameter in volts)
PARAM_SCALE = {"R": 0.1, "D_eff": 1e-9, "delta": 1e-3, "delta_c": 1e-3, "delta_a": 1e-3, "V0": None, "L_p": 1e-5,
               "f_p": 0.1}


# --------------------------------------------------------------------------------------------------------- data
@dataclass
class InterruptWindow:
    """One interrupt. t is time after t* (s, all > 0); V the cell voltage there (V); V_on the steady on-voltage just
    before t* (V); i_on the current density before t* (A/m^2)."""

    t: np.ndarray
    V: np.ndarray
    V_on: float
    i_on: float
    T_C: float
    x_b: float
    area: float
    name: str = ""

    def __post_init__(self):
        self.t, self.V = np.asarray(self.t, float), np.asarray(self.V, float)
        if self.t.shape != self.V.shape or np.any(self.t <= 0) or np.any(np.diff(self.t) <= 0):
            raise ValueError("t must be increasing and > 0 (time after the interrupt), same length as V")


# -------------------------------------------------------------------------------------------------------- model
class _BuildArgs:
    asymmetric = False
    free_R = False
    mode = "lumped"

    def __init__(self, offset, asymmetric=False):
        self.offset = offset
        self.asymmetric = asymmetric


class TransientModel:
    """The cell model for windows at one temperature, bath composition and area.

    thermo: (x, gamma) arrays for Gamma(x) at T_C. c_T in mol/m^3. t_al fixed (lumped mode).
    """

    def __init__(self, x_gamma, gamma, T_C, x_b, area, c_T, t_al, n_z=41, t_end=120.0, offset=False,
                 rtol=1e-7, atol=1e-10, state_scale=1e-3, asymmetric=False, transport=None, max_steps=20_000,
                 porous=None):
        self.cell = E.Cell(E.JaxThermo(x_gamma, gamma), n_z, transport=transport, porous=porous)
        self.consts = {"x_b": x_b, "T": T_C + 273.15, "c_T": c_T, "k_cell": 10.0, "R_leads": 0.05,
                       "i_on": 0.0, "area": area, "t_fixed": t_al, "S": state_scale}
        self.params = ["R", "D_eff"] + (["delta_c", "delta_a"] if asymmetric else ["delta"]) + (["V0"] if offset else [])
        if transport is not None:
            self.params += transport.names()
        if porous is not None:
            self.params += porous.names()
        t_nodes = np.concatenate([[0.0], np.geomspace(5e-3, t_end, 120)])
        self.net = E.build(self.cell, t_nodes, self.consts, _BuildArgs(offset, asymmetric))
        # Tolerances: states are U = (x - x_b)/S, and x near 0.44 is resolved only to ~5.6e-17 in float64, so U to
        # ~5.6e-14 (S = 1e-3). atol must stay well above that: at atol 1e-13 the error estimate late in a relaxation
        # is round-off, steps are accepted or rejected at random (~57% rejected) and solves take 58k steps or fail
        # at max_steps, unpredictably under 1e-5 parameter changes (diag_solver.py). rtol 1e-7 / atol 1e-10 changes
        # V by < 1e-3 mV and takes ~100 steps. max_steps is a guard: a misbehaving solve fails fast.
        self.fs = ForwardSolver(self.net, rtol=rtol, atol=atol, max_steps=max_steps)
        self.T_C, self.x_b, self.area = T_C, x_b, area

        def predict(theta, i_on, t_all):
            th = dict(theta)
            th["i_on"] = i_on  # per-window current: overrides the constant
            X = self.fs.solve(th, t_eval=t_all)
            p = self.net._theta_full(th)
            p["i_on"] = i_on
            return jnp.concatenate([E.v_on(self.cell, {k: v[:1] for k, v in X.items()}, p),
                                    E.v_off(self.cell, X, p)[1:]])

        self._predict = jax.jit(predict)

    def check_window(self, w: InterruptWindow):
        for name, mine, theirs in (("T_C", self.T_C, w.T_C), ("x_b", self.x_b, w.x_b), ("area", self.area, w.area)):
            if abs(mine - theirs) > 1e-9 * max(1.0, abs(mine)):
                raise ValueError(f"window {w.name!r}: {name} = {theirs} but the model was built for {mine}")

    def predict(self, theta: Dict[str, float], w: InterruptWindow) -> np.ndarray:
        """[V_on, V(t_1), ..., V(t_n)] for the window's times."""
        self.check_window(w)
        t_all = jnp.concatenate([jnp.zeros(1), jnp.asarray(w.t)])
        return np.asarray(self._predict({k: jnp.asarray(v) for k, v in theta.items()}, jnp.asarray(w.i_on), t_all))


# ---------------------------------------------------------------------------------------------------------- fit
@dataclass
class WindowFit:
    estimate: Dict[str, float]
    sd: Dict[str, float]  # 1-sd: relative for log parameters, absolute (V) for V0
    corr: np.ndarray
    chi2: float  # reduced chi^2
    nfev: int
    seconds: float
    residuals: np.ndarray  # (model - data)/sigma, V_on first
    message: str
    params: Sequence[str] = field(default_factory=list)

    def report(self, truth: Optional[Dict[str, float]] = None) -> str:
        lines = [f"{self.nfev} forward solves, {self.seconds:.1f} s, reduced chi^2 {self.chi2:.3f} ({self.message})"]
        for n in self.params:
            line = f"  {n:6s} est {self.estimate[n]:.5g}  1-sd {self.sd[n]:.1e}"
            if truth is not None:
                if PARAM_SCALE[n] is None:
                    err, z = self.estimate[n] - truth[n], (self.estimate[n] - truth[n]) / self.sd[n]
                    line += f"  truth {truth[n]:.5g}  err {err:+.2e} V  err/sd {z:+.2f}"
                else:
                    z = np.log(self.estimate[n] / truth[n]) / self.sd[n]
                    line += f"  truth {truth[n]:.5g}  rel. err {self.estimate[n] / truth[n] - 1:+.2e}  err/sd {z:+.2f}"
            lines.append(line)
        lines.append(f"  correlation ({', '.join(self.params)}):\n" + np.array2string(self.corr, precision=3))
        return "\n".join(lines)


def _to_z(theta, params):
    return np.array([np.log(theta[n] / PARAM_SCALE[n]) if PARAM_SCALE[n] else theta[n] / 1e-3 for n in params])


def _from_z(z, params):
    return {n: (PARAM_SCALE[n] * np.exp(z[i]) if PARAM_SCALE[n] else 1e-3 * z[i]) for i, n in enumerate(params)}


def fit_window(model: TransientModel, w: InterruptWindow, guess: Dict[str, float], sigma: float) -> WindowFit:
    """Least squares on the window's V_on and V(t), noise sd sigma (V) on every sample."""
    params = model.params
    data = np.concatenate([[w.V_on], w.V])

    def resid(z):
        return (model.predict(_from_z(z, params), w) - data) / sigma

    t0 = time.time()
    r = least_squares(resid, _to_z(guess, params), diff_step=1e-6)
    est = _from_z(r.x, params)
    chi2 = 2 * r.cost / (r.fun.size - len(params))
    JtJ = r.jac.T @ r.jac
    dead = [params[j] for j in range(len(params)) if not np.any(r.jac[:, j])]
    if dead:
        print(f"  WARNING: no sensitivity to {dead} at the optimum (solver failure, or a parameter at a limit); "
              f"their uncertainty is reported as inf")
    try:
        cov = np.linalg.inv(JtJ) * chi2  # covariance of z (log parameters; V0 in mV)
    except np.linalg.LinAlgError:
        print("  WARNING: singular J^T J (parameters not separately identifiable); pseudo-inverse used")
        cov = np.linalg.pinv(JtJ) * chi2
        for j, n in enumerate(params):
            if n in dead:
                cov[j, j] = np.inf
    sd_z = np.sqrt(np.abs(np.diag(cov)))
    sd = {n: (sd_z[i] if PARAM_SCALE[n] else 1e-3 * sd_z[i]) for i, n in enumerate(params)}
    return WindowFit(estimate=est, sd=sd, corr=cov / np.outer(sd_z, sd_z), chi2=chi2, nfev=r.nfev,
                     seconds=time.time() - t0, residuals=r.fun, message=r.message, params=params)


def synthetic_window(model: TransientModel, truth: Dict[str, float], i_on: float, sigma: float, hz: float,
                     t_end: float, seed: int) -> InterruptWindow:
    t = np.arange(1.0 / hz, t_end, 1.0 / hz)
    w = InterruptWindow(t=t, V=np.zeros_like(t), V_on=0.0, i_on=i_on, T_C=model.T_C, x_b=model.x_b, area=model.area,
                        name=f"synthetic seed {seed}")
    V = model.predict(truth, w)
    V = V + np.random.default_rng(seed).normal(0.0, sigma, V.size)
    w.V_on, w.V = float(V[0]), V[1:]
    return w


# ---------------------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="the toy problem")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--sigma", type=float, default=2e-4, help="voltage noise sd (V)")
    ap.add_argument("--hz", type=float, default=100.0)
    ap.add_argument("--t-end", type=float, default=120.0)
    ap.add_argument("--i-on", type=float, default=200.0, help="A/m^2")
    ap.add_argument("--t-al", type=float, default=0.28, help="fixed t_Al used for fitting")
    ap.add_argument("--t-al-true", type=float, help="t_Al used to simulate (default: same as --t-al)")
    ap.add_argument("--offset", action="store_true", help="fit a voltage offset V0")
    ap.add_argument("--gamma", type=float, default=7.9)
    ap.add_argument("--table", help="activity table .npz")
    ap.add_argument("--T-C", type=float, default=646.0)
    ap.add_argument("--x-b", type=float, default=0.47)
    ap.add_argument("--c-T", type=float, default=3e4)
    ap.add_argument("--area", type=float, default=1e-3)
    ap.add_argument("--n-z", type=int, default=41)
    ap.add_argument("--truth", default="0.068,0.72e-9,1e-3", help="R, D_eff, delta[, V0]")
    ap.add_argument("--guess", default="0.09,0.45e-9,0.7e-3", help="R, D_eff, delta[, V0]")
    a = ap.parse_args(argv)
    if not a.synthetic:
        ap.error("only --synthetic for now; measured windows come from the loader in the next step")

    if a.table:
        xk, gk = E.load_gamma(a.table, a.T_C, 0)
    else:
        xk = np.linspace(0.25, 0.62, 400)
        gk = np.full_like(xk, a.gamma)
    kw = dict(T_C=a.T_C, x_b=a.x_b, area=a.area, c_T=a.c_T, n_z=a.n_z, t_end=a.t_end, offset=a.offset)
    fit_model = TransientModel(xk, gk, t_al=a.t_al, **kw)
    sim_model = fit_model if a.t_al_true is None else TransientModel(xk, gk, t_al=a.t_al_true, **kw)

    names = fit_model.params
    truth = dict(zip(names, (float(v) for v in a.truth.split(","))))
    guess = dict(zip(names, (float(v) for v in a.guess.split(","))))
    if a.offset:
        truth.setdefault("V0", 0.040)
        guess.setdefault("V0", 0.0)
    print(f"device {jax.devices()[0].platform}; t_Al simulate {a.t_al_true or a.t_al}, fit {a.t_al}; truth {truth}")

    z_all = []
    for seed in range(a.seeds):
        w = synthetic_window(sim_model, truth, a.i_on, a.sigma, a.hz, a.t_end, seed)
        res = fit_window(fit_model, w, guess, a.sigma)
        print(f"\nseed {seed}: " + res.report(truth))
        z_all.append([np.log(res.estimate[n] / truth[n]) / res.sd[n] if PARAM_SCALE[n] else
                      (res.estimate[n] - truth[n]) / res.sd[n] for n in names])
    if a.seeds >= 10:
        z = np.array(z_all)
        print("\nacross seeds (err/sd): mean " + np.array2string(z.mean(0), precision=2)
              + ", sd " + np.array2string(z.std(0, ddof=1), precision=2)
              + f", fraction within 2 sd {np.mean(np.all(np.abs(z) < 2, axis=1)):.2f}"
              + "  (unbiased and honest: mean ~0, sd ~1)")


if __name__ == "__main__":
    main()