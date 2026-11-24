"""Monte Carlo propagation of uncertainty through the inverse procedure.

Each draw perturbs independent inputs and re-runs the whole analysis:
  calibration (k_cell, R_leads)   sampled from the fitted covariance
  c_T                             lognormal around the configured value (its spread comes from the density model)
  thermodynamics                  one activity table per draw (posterior draws of the parameters), if supplied
  measurement noise               i.i.d. Gaussian on V; sd estimated from the sqrt(t) fit residuals unless given

Failed draws are recorded as NaN and counted in the output; they are never silently dropped.
The sqrt(t) residual estimate of the noise includes model misfit, so on real data it is an upper bound.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Union

import numpy as np

from .runs import Run
from .system import Calibration, ElectrochemicalSystem, ProcedureConfig
from .thermo_table import TableThermo


@dataclass
class DrawSpec:
    n_draws: int = 200
    seed: int = 0
    c_T_rel_sd: float = 0.0  # sd of ln c_T (0 = fixed)
    V_noise_sd: Optional[float] = None  # V; None = estimate from the data
    use_calibration_cov: bool = True


def estimate_V_noise(run: Run, cfg: ProcedureConfig) -> float:
    """Median over cycles of the residual sd of the sqrt(t) fit (eq. 5)."""
    sds = []
    for cyc in run.cycles:
        ts = cyc.t_star
        m = (run.t > ts) & (run.t <= ts + cfg.off_window_s)
        tau = run.t[m] - ts
        V = run.V[m]
        if tau.size < 4:
            continue
        x = np.sqrt(tau)
        p = np.polyfit(x, V, 1)
        resid = V - np.polyval(p, x)
        sds.append(math.sqrt(float(np.sum(resid ** 2)) / (tau.size - 2)))
    if not sds:
        raise ValueError("cannot estimate V noise: no usable off-current windows")
    return float(np.median(sds))


def _draw_calibration(cal: Calibration, rng: np.random.Generator, use_cov: bool) -> Calibration:
    if use_cov and cal.cov is not None:
        k, R = rng.multivariate_normal([cal.k_cell, cal.R_leads], np.asarray(cal.cov))
    else:
        k_se = cal.k_cell_se if np.isfinite(cal.k_cell_se) else 0.0
        R_se = cal.R_leads_se if np.isfinite(cal.R_leads_se) else 0.0
        k = rng.normal(cal.k_cell, k_se)
        R = rng.normal(cal.R_leads, R_se)
    return dataclasses.replace(cal, k_cell=float(k), R_leads=float(R))


def _summary(a: np.ndarray) -> Dict[str, object]:
    """Median and 16/84 percentiles (ignoring NaN). For a 2-D array, per column."""
    def stats(x):
        x = x[np.isfinite(x)]
        if x.size == 0:
            return {"median": float("nan"), "p16": float("nan"), "p84": float("nan"), "mean": float("nan"),
                    "sd": float("nan"), "n": 0}
        return {"median": float(np.median(x)), "p16": float(np.percentile(x, 16)),
                "p84": float(np.percentile(x, 84)), "mean": float(np.mean(x)),
                "sd": float(np.std(x, ddof=1)) if x.size > 1 else 0.0, "n": int(x.size)}
    if a.ndim == 1:
        return stats(a)
    return [stats(a[:, j]) for j in range(a.shape[1])]


def run_monte_carlo(run: Run, cfg: ProcedureConfig, cal: Calibration,
                    tables: Union[TableThermo, Sequence[TableThermo]], T_C: float, spec: DrawSpec) -> dict:
    """Re-run the whole analysis for each draw. Returns arrays over draws and per-quantity summaries."""
    if cfg.c_T is None:
        raise ValueError("config.c_T is required")
    n = spec.n_draws
    if isinstance(tables, TableThermo):
        table_list = [tables] * n
    else:
        table_list = list(tables)
        if len(table_list) != n:
            raise ValueError(f"got {len(table_list)} tables for {n} draws")

    rng = np.random.default_rng(spec.seed)
    sigma = spec.V_noise_sd if spec.V_noise_sd is not None else estimate_V_noise(run, cfg)
    n_cyc = len(run.cycles)
    arr = {
        "c_T": np.full(n, np.nan),
        "t_Al": np.full(n, np.nan),
        "D_Al": np.full(n, np.nan),
        "K_1": np.full(n, np.nan),
        "K_c": np.full((n, n_cyc), np.nan),
        "R_ohm": np.full((n, n_cyc), np.nan),
    }
    ok = np.zeros(n, dtype=bool)
    errors = []
    flag_counts: Dict[str, int] = {}

    for d in range(n):
        cal_d = _draw_calibration(cal, rng, spec.use_calibration_cov)
        cT = cfg.c_T * math.exp(spec.c_T_rel_sd * rng.standard_normal())
        cfg_d = dataclasses.replace(cfg, c_T=cT)
        noise = rng.normal(0.0, sigma, run.V.size) if sigma > 0 else np.zeros(run.V.size)
        run_d = dataclasses.replace(run, V=run.V + noise)
        arr["c_T"][d] = cT
        try:
            system = ElectrochemicalSystem({T_C: table_list[d]}, cfg_d, cal_d)
            out = system.analyze(run_d)
        except Exception as e:  # recorded, never dropped silently
            errors.append(f"draw {d}: {type(e).__name__}: {e}")
            continue
        ok[d] = True
        arr["t_Al"][d] = system.t_Al
        arr["D_Al"][d] = system.D_Al
        arr["K_1"][d] = system.K_1
        for j, r in enumerate(out):
            if r.K_c is not None:
                arr["K_c"][d, j] = r.K_c
            if r.R_ohm is not None:
                arr["R_ohm"][d, j] = r.R_ohm
            for f in r.flags:
                flag_counts[f] = flag_counts.get(f, 0) + 1

    return {
        "n_draws": n,
        "n_ok": int(ok.sum()),
        "failed": errors,
        "V_noise_sd": float(sigma),
        "flag_counts": flag_counts,
        "arrays": arr,
        "summary": {k: _summary(v) for k, v in arr.items()},
    }
