"""ElectrochemicalSystem: inverse interrupt procedure (K_c,j and R_Omega,j) for one cell.

Implements "Estimating K and R_Omega at Each Current Interrupt" (Nov 2026). Equation numbers refer to that note.
Choices the note does not specify are in ProcedureConfig and marked ASSUMED; they must be confirmed before results
are used.

Method order: calibrate -> prepare_run -> estimate_transference -> first_interrupt -> process_interrupt -> analyze.
Units: V, A, s, K, m, mol. Concentrations c_T in mol/m^3, K_c in mol m^-2 s^-1 (K = c_T D / delta).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import brentq

from .runs import InterruptResult, Run
from .thermo_table import OutOfTable, TableThermo

FARADAY = 96485.33212  # C/mol
R_GAS = 8.314462618  # J/(mol K)


@dataclass(frozen=True)
class Calibration:
    """Cell constant and lead resistance from a reference melt (Section 4.2, eq. 6)."""

    k_cell: float  # [1/m]
    R_leads: float  # [Ohm]
    k_cell_se: float = float("nan")
    R_leads_se: float = float("nan")
    resid_rms: float = float("nan")  # scatter about the line: the calibration uncertainty
    n_points: int = 0
    source: str = ""
    cov: Optional[tuple] = None  # 2x2 covariance of (k_cell, R_leads), as nested tuples


@dataclass
class ProcedureConfig:
    """Settings for the procedure. Entries marked ASSUMED are not in the note."""

    # REQUIRED for estimate_transference. Total cation-equivalent concentration c_T [mol/m^3]. The note uses c_T in
    # eqs. 0, 7 and 8 but does not give its value or how to obtain it (listed as a gap).
    c_T: Optional[float] = None
    C_relax: float = 4.0 / math.pi ** 2  # eq. 8 constant; the geometry behind it is not stated in the note (ASSUMED)
    steady_window_s: float = 2.0  # Section 4.1 step 1 (note: last ~2 s of on-current samples)
    drift_tol: float = 0.01  # Section 4.1 step 1 (note: ~1% of the overpotential)
    off_window_s: float = 0.5  # upper end of the sqrt(t) fit (note: 0.1-0.5 s) (ASSUMED: 0.5 s)
    skip_first_off: int = 0  # note: skip the first off sample only if the double layer contaminates it
    tail_start_s: float = 2.0  # start of the exponential tail fit (ASSUMED)
    relax_end_s: float = 10.0  # end of the exponential tail fit (ASSUMED)
    early_cycles: int = 3  # early cycles before R starts to fall (ASSUMED)
    k_tol: float = 1e-6  # relative consistency tolerance for K_c,1 against K_1


# ---------------------------------------------------------------------- small fits (Section 4.1)
def _fit_sqrt_intercept(tau: np.ndarray, V: np.ndarray) -> float:
    """Intercept eta_0 of V = eta_0 - b sqrt(tau) (eq. 5)."""
    p = np.polyfit(np.sqrt(tau), V, 1)
    return float(p[1])


def _fit_exp_tau(tau: np.ndarray, V: np.ndarray) -> Optional[float]:
    """tau of V = A exp(-tau / tau_r), from a log-linear fit over samples with V > 0. None if not decaying."""
    m = V > 0
    if m.sum() < 3:
        return None
    p = np.polyfit(tau[m], np.log(V[m]), 1)
    if p[0] >= 0:
        return None
    return float(-1.0 / p[0])


def _solve_transference(s: float) -> float:
    """Solve t = s (1 - t)^3 on (0, 1) (eq. 9). Exactly one root for s >= 0."""
    if s < 0:
        raise ValueError("s = alpha G must be non-negative")
    if s == 0.0:
        return 0.0
    return float(brentq(lambda t: t - s * (1.0 - t) ** 3, 0.0, 1.0, xtol=1e-14))


class ElectrochemicalSystem:
    """Cell, melt and procedure for inverse K_c,j and R_Omega,j estimation.

    Parameters
    ----------
    tables : dict
        {T_C: TableThermo} for the runs to analyse (one parameter draw). Each run is matched to the table at its
        temperature; no interpolation between temperatures.
    config : ProcedureConfig
    calibration : Calibration or None
        Required before any conductivity-dependent step. Set by calibrate() or passed in.
    """

    def __init__(self, tables: Dict[float, TableThermo], config: Optional[ProcedureConfig] = None,
                 calibration: Optional[Calibration] = None) -> None:
        if not tables:
            raise ValueError("at least one TableThermo is required")
        self.tables = {float(k): v for k, v in tables.items()}
        self.config = config or ProcedureConfig()
        self.calibration = calibration
        self.t_Al: Optional[float] = None  # run-level transference number (Section 4.3)
        self.D_Al: Optional[float] = None  # run-level Al diffusivity [m^2/s]
        self.kappa: Optional[float] = None  # melt conductivity from the first interrupt [S/m]
        self.K_1: Optional[float] = None  # symmetric-cell K at the first interrupt (Section 4.4)

    # ------------------------------------------------------------------ helpers
    def thermo_for(self, run: Run) -> TableThermo:
        T_C = run.T - 273.15
        keys = np.array(sorted(self.tables))
        k = float(keys[np.argmin(np.abs(keys - T_C))])
        if abs(k - T_C) > 0.01:
            raise OutOfTable(f"no table at {T_C:.2f} C (tables at {keys.tolist()} C)")
        return self.tables[k]

    def prepare_run(self, run: Run) -> TableThermo:
        """Check the run against its table (oxide, composition, liquid window) and return the table."""
        if run.w_O != 0.0:
            raise NotImplementedError("oxide (w_O > 0) is not supported: the activity tables are oxide-free")
        th = self.thermo_for(run)
        if not (th.x_lo <= run.x_b <= th.x_hi):
            raise OutOfTable(f"bulk x_b = {run.x_b:.4f} outside the table [{th.x_lo:.4f}, {th.x_hi:.4f}]")
        if not th.in_liquid_window(run.x_b):
            raise ValueError(f"bulk x_b = {run.x_b:.4f} is outside the liquid window of its table")
        return th

    def _cal(self) -> Calibration:
        if self.calibration is None:
            raise RuntimeError("calibrate() (or pass a Calibration) before this step")
        return self.calibration

    def _need_t(self) -> float:
        if self.t_Al is None:
            raise RuntimeError("estimate_transference() must run before this step (needs t_Al)")
        return self.t_Al

    @staticmethod
    def _k_prefactor(run: Run, t_al: float) -> float:
        """(1 - t_Al) R T / (3 F): the prefactor of the eta integrals (eq. 2)."""
        return (1.0 - t_al) * R_GAS * run.T / (3.0 * FARADAY)

    # ------------------------------------------------------------------ Section 4.2: calibration
    def calibrate(self, T_points, R_points, kappa_ref, source: str = "") -> Calibration:
        """Fit R_Omega = R_leads + k_cell / kappa_ref(T) (eq. 6). T in kelvin.

        The scatter about the line is returned as resid_rms; the note treats it as the calibration uncertainty.
        """
        T = np.asarray(T_points, float)
        R = np.asarray(R_points, float)
        if T.size < 2:
            raise ValueError("calibration needs at least two temperatures")
        kap = np.array([float(kappa_ref(t)) for t in T])
        if np.any(kap <= 0):
            raise ValueError("reference conductivity must be positive")
        X = 1.0 / kap
        p, cov = np.polyfit(X, R, 1, cov=True)
        k_cell, R_leads = float(p[0]), float(p[1])
        resid = R - (R_leads + k_cell * X)
        dof = T.size - 2
        if dof > 0:
            se = np.sqrt(np.diag(cov))
            k_se, R_se = float(se[0]), float(se[1])
            rms = float(np.sqrt(np.sum(resid ** 2) / dof))
            cov_t = tuple(tuple(float(v) for v in row) for row in cov)
        else:
            k_se = R_se = rms = float("nan")
            cov_t = None
        self.calibration = Calibration(k_cell=k_cell, R_leads=R_leads, k_cell_se=k_se, R_leads_se=R_se,
                                       resid_rms=rms, n_points=int(T.size), source=source, cov=cov_t)
        return self.calibration

    def conductivity(self, R_ohm_1: float) -> float:
        """kappa = k_cell / (R_Omega,1 - R_leads) (eq. 6, Section 4.2 step 2)."""
        cal = self._cal()
        if R_ohm_1 <= cal.R_leads:
            raise ValueError(f"first-interrupt R_Omega {R_ohm_1:.4g} Ohm does not exceed R_leads {cal.R_leads:.4g} Ohm")
        return cal.k_cell / (R_ohm_1 - cal.R_leads)

    # ------------------------------------------------------------------ Section 4.1: one interrupt
    def read_interrupt(self, run: Run, j: int) -> InterruptResult:
        """Steady-state check, on-voltage, sqrt(t) intercept eta_tot, R_Omega,j and tau_j for interrupt j."""
        cfg = self.config
        cyc = run.cycles[j]
        ts = cyc.t_star
        t, V = run.t, run.V
        res = InterruptResult(j=j, i_j=cyc.I_on / run.area)

        # steps 1-2: on-voltage and steady-state check
        on = (t >= ts - cfg.steady_window_s) & (t < ts)
        if on.sum() < 3:
            res.flags.append("too_few_on_samples")
            return res
        slope, V_on = np.polyfit(t[on] - ts, V[on], 1)
        res.V_on = float(V_on)  # linear fit extrapolated to t*
        drift = abs(slope) * cfg.steady_window_s
        if drift > cfg.drift_tol * abs(np.mean(V[on])):
            res.flags.append("not_steady_state")

        # step 3: overpotential at the interrupt from the sqrt(t) relaxation
        off = np.flatnonzero((t > ts) & (t <= ts + cfg.off_window_s))[cfg.skip_first_off:]
        if off.size < 3:
            res.flags.append("too_few_off_samples")
        else:
            res.eta_tot = _fit_sqrt_intercept(t[off] - ts, V[off])

        # step 4: ohmic resistance
        if res.eta_tot is not None:
            if cyc.I_on <= 0:
                res.flags.append("nonpositive_current")
            else:
                res.R_ohm = (res.V_on - res.eta_tot) / cyc.I_on

        # step 5: relaxation time from the exponential tail (used only in Section 4.3)
        tail = (t >= ts + cfg.tail_start_s) & (t <= ts + cfg.relax_end_s)
        if tail.sum() >= 3:
            res.tau = _fit_exp_tau(t[tail] - ts, V[tail])
        if res.tau is None:
            res.flags.append("no_relaxation_tail")
        return res

    # ------------------------------------------------------------------ Section 4.3: transference (run level)
    def estimate_transference(self, run: Run, early_cycles: Optional[int] = None):
        """Estimate t_Al and D_Al from the early interrupts (eqs. 7-9). Returns (t_Al, D_Al)."""
        cfg = self.config
        if cfg.c_T is None:
            raise ValueError("config.c_T (mol/m^3) is required for eq. 7; it is a listed gap in the note")
        n = early_cycles or cfg.early_cycles
        if n > len(run.cycles):
            raise ValueError(f"need {n} early cycles, the run has {len(run.cycles)}")
        th = self.prepare_run(run)
        reads = [self.read_interrupt(run, j) for j in range(n)]
        if reads[0].R_ohm is None:
            raise ValueError(f"cycle 0 has no ohmic resistance: {reads[0].flags}")
        kappa = self.conductivity(reads[0].R_ohm)

        cT, xb, T = cfg.c_T, run.x_b, run.T
        alpha = 9.0 * FARADAY ** 2 * cT * xb / (R_GAS * T * kappa)  # eq. 7
        dphi_b = float(th.dphi(xb))
        G_vals: List[float] = []
        for r in reads:
            if "not_steady_state" in r.flags or r.tau is None or r.eta_tot is None or r.i_j is None:
                continue
            eta_c = r.eta_tot / 2.0  # symmetric early cycles (note, Section 4.3)
            if eta_c <= 0:
                continue
            G_vals.append(r.tau * dphi_b * (R_GAS * T * r.i_j) ** 2
                          / (cfg.C_relax * cT ** 2 * (9.0 * FARADAY ** 2 * xb * eta_c) ** 2))  # eq. 8
        if not G_vals:
            raise ValueError("no usable early cycles for the transference estimate")
        G = float(np.mean(G_vals))
        t_al = _solve_transference(alpha * G)
        self.t_Al = t_al
        self.D_Al = t_al / alpha
        self.kappa = kappa
        return self.t_Al, self.D_Al

    # ------------------------------------------------------------------ Section 4.4: first interrupt
    def first_interrupt(self, run: Run, cycle_index: int = 0) -> float:
        """Solve eq. 10 for K_1 with symmetric electrodes. Sets and returns self.K_1."""
        th = self.prepare_run(run)
        t_al = self._need_t()
        r = self.read_interrupt(run, cycle_index)
        if r.eta_tot is None or r.i_j is None or r.eta_tot <= 0:
            raise ValueError(f"cycle {cycle_index} has no usable overpotential: {r.flags}")
        i, eta_tot, xb = r.i_j, r.eta_tot, run.x_b
        k = self._k_prefactor(run, t_al)
        Pb = float(th.phi(xb))
        plo, phi_hi = th.phi_range()
        # K is bounded below: both surface compositions must stay inside the table
        K_min = i / (3.0 * FARADAY * min(Pb - plo, phi_hi - Pb))

        def f(K: float) -> float:
            d = i / (3.0 * FARADAY * K)
            pc, pa = Pb - d, Pb + d
            if pc < plo or pa > phi_hi:
                return np.inf  # beyond the table: polarization too large for this K
            xa = float(th.phi_inv(pa))
            xc = float(th.phi_inv(pc))
            return k * (float(th.I(xa)) - float(th.I(xc))) - eta_tot  # eta_a + eta_c - eta_tot

        lo = math.log(K_min * (1.0 + 1e-9))
        if f(math.exp(lo)) < 0:
            raise ValueError("root lies at the table boundary; K_1 cannot be bracketed")
        hi = math.log(K_min * 10.0)
        while f(math.exp(hi)) > 0:
            hi += math.log(10.0)
            if hi > 200.0:
                raise ValueError("could not bracket K_1")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if f(math.exp(mid)) > 0:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-13:
                break
        self.K_1 = math.exp(0.5 * (lo + hi))
        return self.K_1

    # ------------------------------------------------------------------ Section 4.5: later interrupts
    def process_interrupt(self, run: Run, j: int) -> InterruptResult:
        """Anode x_a,j from K_a = K_1; cathode overpotential and x_c,j; K_c,j for interrupt j."""
        if self.K_1 is None:
            raise RuntimeError("first_interrupt() must run before process_interrupt() (needs K_a = K_1)")
        th = self.prepare_run(run)
        r = self.read_interrupt(run, j)
        if r.eta_tot is None or r.i_j is None:
            return r
        t_al = self._need_t()
        k = self._k_prefactor(run, t_al)
        i, xb = r.i_j, run.x_b
        Pb = float(th.phi(xb))
        plo, phi_hi = th.phi_range()

        # step 1: anode
        pa = Pb + i / (3.0 * FARADAY * self.K_1)
        if pa > phi_hi:
            r.flags.append("anode_out_of_table")
            return r
        xa = float(th.phi_inv(pa))
        Ib = float(th.I(xb))
        eta_a = k * (float(th.I(xa)) - Ib)
        eta_c = r.eta_tot - eta_a
        r.x_a, r.eta_a, r.eta_c = xa, eta_a, eta_c

        # steps 2-3: cathode overpotential and surface composition (eta_c decreases with x_c)
        if eta_c <= 0:
            r.flags.append("eta_c_nonpositive")
            return r
        g = lambda x: k * (Ib - float(th.I(x))) - eta_c
        if g(th.x_lo) < 0:
            r.flags.append("cathode_out_of_table")
            return r
        xc = brentq(g, th.x_lo, xb, xtol=1e-12)
        r.x_c = xc

        # step 4: transport coefficient
        r.K_c = i / (3.0 * FARADAY * (Pb - float(th.phi(xc))))
        if not (th.in_liquid_window(xa) and th.in_liquid_window(xc)):
            r.flags.append("outside_liquid_window")
        return r

    # ------------------------------------------------------------------ driver
    def analyze(self, run: Run) -> List[InterruptResult]:
        """Run the whole procedure. Interrupt 0 is checked against K_1 (it must reproduce it)."""
        self._cal()
        self.prepare_run(run)
        self.estimate_transference(run)
        self.first_interrupt(run, 0)
        out = [self.process_interrupt(run, j) for j in range(len(run.cycles))]
        if out and out[0].K_c is not None:
            if abs(out[0].K_c - self.K_1) / self.K_1 > self.config.k_tol:
                out[0].flags.append("K_c1_ne_K1")
        return out
