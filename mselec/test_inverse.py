"""Round-trip tests for the inverse interrupt procedure.

The forward model is independent of the solver code: for Gamma = 1, Phi' = (1+2x)/(1-x) and
Phi = -2x - 3 ln(1-x) in closed form; surface compositions come from root-finding on that Phi; the eta integrals
come from scipy quad. Recovering the inputs of this forward model tests the inverse algebra (eqs. 2, 3, 8, 9, 10
and the Section 4.1 fits). It does not test the note's physics: eq. 8 uses eta_c = eta_tot/2, and the synthetic early
cycles are built with that same definition, and the table's integrals are checked against quad at 1e-4 relative.

Run: python tests/test_inverse.py     (or pytest)
"""

import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # directory that contains the saltdb package

from saltdb.electrochem import Calibration, ElectrochemicalSystem, ProcedureConfig, TableThermo  # noqa: E402
from saltdb.electrochem.runs import InterruptCycle, Run  # noqa: E402
from saltdb.electrochem.system import _fit_exp_tau, _fit_sqrt_intercept  # noqa: E402
from saltdb.electrochem.thermo_table import OutOfTable  # noqa: E402

F = 96485.33212
RG = 8.314462618
TC = 650.0
T = TC + 273.15
XB = 0.40
AREA = 1e-3
I_ON = 4.0
I_DENS = I_ON / AREA  # 4000 A/m^2
K_CELL, R_LEADS, KAPPA = 50.0, 0.05, 200.0
R_TOT = R_LEADS + K_CELL / KAPPA
TRUE_T = 0.3
CT = 3000.0
K_TRUE = 0.2
C_RELAX = 4.0 / math.pi ** 2


def closed_phi(x):
    return -2.0 * x - 3.0 * np.log(1.0 - x)


def dphi_closed(s):
    return (1.0 + 2.0 * s) / (1.0 - s)


def forward(K_a, K_c, i, t):
    """Steady-state forward map: returns (eta_tot, eta_a, eta_c, x_a, x_c)."""
    k = (1.0 - t) * RG * T / (3.0 * F)
    Pb = closed_phi(XB)
    xa = brentq(lambda x: closed_phi(x) - (Pb + i / (3.0 * F * K_a)), XB, 0.545)
    xc = brentq(lambda x: closed_phi(x) - (Pb - i / (3.0 * F * K_c)), 0.301, XB)
    ea = k * quad(lambda s: dphi_closed(s) / s, XB, xa)[0]
    ec = k * quad(lambda s: dphi_closed(s) / s, xc, XB)[0]
    return ea + ec, ea, ec, xa, xc


def make_thermo(n=1000):
    x = np.linspace(0.30, 0.55, n)
    return TableThermo(x, np.ones_like(x), T_C=TC)


def make_system(early=3, c_T=CT, with_cal=True):
    cal = Calibration(k_cell=K_CELL, R_leads=R_LEADS) if with_cal else None
    return ElectrochemicalSystem({TC: make_thermo()}, ProcedureConfig(c_T=c_T, early_cycles=early), cal)


def build_run(specs, dt=0.1):
    """Synthetic record. Each spec: eta_tot (V), R (Ohm), I (A), tau_r (s). Cycle = 10 s on + 30 s off."""
    per = 40.0
    t = np.round(np.arange(int(round(len(specs) * per / dt))) * dt, 6)
    V = np.zeros_like(t)
    cycles = []
    for c, sp in enumerate(specs):
        start = c * per
        ts = start + 10.0
        on = (t >= start) & (t < ts)
        V[on] = sp["eta_tot"] + sp["I"] * sp["R"]
        off = (t >= ts) & (t < start + per)
        tau = t[off] - ts
        eta = sp["eta_tot"]
        v = np.where(tau < 2.0, eta - 0.01 * np.sqrt(tau), eta * np.exp(-(tau - 2.0) / sp["tau_r"]))
        V[off] = v
        cycles.append(InterruptCycle(t_star=ts, I_on=sp["I"], Q=0.0))
    return Run(t=t, V=V, cycles=cycles, T=T, w_O=0.0, x_b=XB, area=AREA)


def tau_from_G(G, eta_tot):
    """Invert eq. 8 for tau_j with eta_c = eta_tot / 2."""
    dphi_b = (1.0 + 2.0 * XB) / (1.0 - XB)
    eta_c = eta_tot / 2.0
    return G * C_RELAX * CT ** 2 * (9.0 * F ** 2 * XB * eta_c) ** 2 / (dphi_b * (RG * T * I_DENS) ** 2)


def test_calibration():
    def kap(Tk):
        return 1.0 + 0.002 * (Tk - 900.0)

    Ts = [900.0, 920.0, 940.0, 960.0]
    Rs = [R_LEADS + K_CELL / kap(t) for t in Ts]
    cal = ElectrochemicalSystem({TC: make_thermo()}).calibrate(Ts, Rs, kap, source="synthetic")
    assert abs(cal.k_cell - K_CELL) < 1e-8 and abs(cal.R_leads - R_LEADS) < 1e-10
    assert cal.resid_rms < 1e-8


def test_fits():
    tau = np.linspace(0.1, 0.5, 5)
    assert abs(_fit_sqrt_intercept(tau, 0.123 - 0.02 * np.sqrt(tau)) - 0.123) < 1e-12
    tau2 = np.linspace(2.0, 10.0, 20)
    assert abs(_fit_exp_tau(tau2, 0.05 * np.exp(-(tau2 - 2.0) / 1.7)) - 1.7) < 1e-10


def test_transference_round_trip():
    eta = forward(K_TRUE, K_TRUE, I_DENS, TRUE_T)[0]
    alpha = 9.0 * F ** 2 * CT * XB / (RG * T * KAPPA)
    D_true = TRUE_T / alpha
    G = D_true / (1.0 - TRUE_T) ** 3
    tau = tau_from_G(G, eta)
    run = build_run([dict(eta_tot=eta, I=I_ON, R=R_TOT, tau_r=tau)] * 3)
    s = make_system()
    t_est, D_est = s.estimate_transference(run)
    assert abs(t_est - TRUE_T) < 1e-6, t_est
    assert abs(D_est / D_true - 1) < 1e-6


def test_first_interrupt_round_trip():
    s = make_system()
    s.t_Al = TRUE_T
    eta = forward(K_TRUE, K_TRUE, I_DENS, TRUE_T)[0]
    run = build_run([dict(eta_tot=eta, I=I_ON, R=R_TOT, tau_r=1.0)])
    K1 = s.first_interrupt(run, 0)
    assert abs(K1 / K_TRUE - 1) < 1e-4, K1


def test_process_round_trip():
    s = make_system()
    s.t_Al = TRUE_T
    Kc_list = [K_TRUE, 0.15, 0.30, 0.25]
    specs = [dict(eta_tot=forward(K_TRUE, Kc, I_DENS, TRUE_T)[0], I=I_ON, R=R_TOT, tau_r=1.0) for Kc in Kc_list]
    run = build_run(specs)
    s.K_1 = K_TRUE
    for j, Kc in enumerate(Kc_list):
        r = s.process_interrupt(run, j)
        assert not r.flags, (j, r.flags)
        assert abs(r.K_c / Kc - 1) < 1e-4, (j, r.K_c, Kc)
        assert abs(r.R_ohm - R_TOT) < 1e-9, (j, r.R_ohm)


def test_analyze_round_trip():
    eta0 = forward(K_TRUE, K_TRUE, I_DENS, TRUE_T)[0]
    alpha = 9.0 * F ** 2 * CT * XB / (RG * T * KAPPA)
    tau = tau_from_G(TRUE_T / alpha / (1.0 - TRUE_T) ** 3, eta0)
    Kc_list = [K_TRUE, 0.15, 0.30, 0.25]
    specs = [dict(eta_tot=forward(K_TRUE, Kc, I_DENS, TRUE_T)[0], I=I_ON, R=R_TOT, tau_r=tau) for Kc in Kc_list]
    run = build_run(specs)
    s = make_system(early=1)  # only cycle 0 is symmetric, so only it may feed the transference estimate
    out = s.analyze(run)
    assert abs(s.t_Al - TRUE_T) < 1e-6
    assert not out[0].flags, out[0].flags
    for j, Kc in enumerate(Kc_list):
        assert abs(out[j].K_c / Kc - 1) < 1e-4, (j, out[j].K_c, Kc)


def test_table_refuses_extrapolation():
    th = make_thermo()
    for bad in (0.25, 0.60):
        try:
            th.phi(bad)
            raise AssertionError(f"x={bad} should raise")
        except OutOfTable:
            pass
    p_lo, p_hi = th.phi_range()
    try:
        th.phi_inv(p_hi + 1.0)
        raise AssertionError("Phi beyond range should raise")
    except OutOfTable:
        pass


def test_table_integrals_match_quad():
    th = make_thermo()
    x = 0.45
    ref = closed_phi(x) - closed_phi(0.30)
    assert abs(float(th.phi(x)) / ref - 1) < 1e-4
    ref_I = quad(lambda s: dphi_closed(s) / s, 0.40, x)[0]
    assert abs((float(th.I(x)) - float(th.I(0.40))) / ref_I - 1) < 1e-4


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)} tests passed")
