"""Tests for the Monte Carlo layer. Reuses the synthetic helpers in test_inverse.py."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from test_inverse import (CT, I_ON, K_TRUE, R_TOT, TC, TRUE_T, build_run, forward, make_system,  # noqa: E402
                          make_thermo, tau_from_G)
from saltdb.electrochem import Calibration, DrawSpec, ProcedureConfig, estimate_V_noise, run_monte_carlo  # noqa: E402
from saltdb.electrochem import Calibration as Cal  # noqa: E402

F = 96485.33212
RG = 8.314462618
T = TC + 273.15
XB = 0.40
KAPPA = 200.0


def synthetic_run():
    eta0 = forward(K_TRUE, K_TRUE, I_ON / 1e-3, TRUE_T)[0]
    alpha = 9.0 * F ** 2 * CT * XB / (RG * T * KAPPA)
    tau = tau_from_G((TRUE_T / alpha) / (1.0 - TRUE_T) ** 3, eta0)
    return build_run([dict(eta_tot=eta0, I=I_ON, R=R_TOT, tau_r=tau)] * 3)


def base():
    cfg = ProcedureConfig(c_T=CT, early_cycles=3)
    cal = Cal(k_cell=50.0, R_leads=0.05)
    return cfg, cal


def test_no_spread_reproduces_point_estimate():
    run = synthetic_run()
    cfg, cal = base()
    res = run_monte_carlo(run, cfg, cal, make_thermo(), TC,
                          DrawSpec(n_draws=5, seed=1, c_T_rel_sd=0.0, V_noise_sd=0.0, use_calibration_cov=False))
    assert res["n_ok"] == 5 and not res["failed"]
    t = res["arrays"]["t_Al"]
    assert np.allclose(t, TRUE_T, atol=1e-6), t
    assert np.allclose(res["arrays"]["K_c"][:, 0] / K_TRUE, 1.0, atol=5e-3)


def test_c_T_spread_is_centred_on_truth():
    run = synthetic_run()
    cfg, cal = base()
    res = run_monte_carlo(run, cfg, cal, make_thermo(), TC,
                          DrawSpec(n_draws=200, seed=2, c_T_rel_sd=0.10, V_noise_sd=0.0, use_calibration_cov=False))
    s = res["summary"]["t_Al"]
    assert res["n_ok"] > 190
    assert s["sd"] > 1e-3, s  # the spread propagates
    assert abs(s["median"] - TRUE_T) < 0.01, s
    assert s["p16"] < TRUE_T < s["p84"], s


def test_seed_is_reproducible():
    run = synthetic_run()
    cfg, cal = base()
    spec = DrawSpec(n_draws=20, seed=7, c_T_rel_sd=0.05, V_noise_sd=1e-4, use_calibration_cov=False)
    a = run_monte_carlo(run, cfg, cal, make_thermo(), TC, spec)["arrays"]["t_Al"]
    b = run_monte_carlo(run, cfg, cal, make_thermo(), TC, spec)["arrays"]["t_Al"]
    assert np.array_equal(a, b)


def test_noise_estimate_zero_on_noiseless_data():
    run = synthetic_run()
    cfg, _ = base()
    assert estimate_V_noise(run, cfg) < 1e-10


def test_calibration_covariance_is_sampled():
    # a calibration whose k_cell and R_leads are correlated; draws must reproduce the covariance
    cov = ((4.0, 0.1), (0.1, 0.01))  # positive definite: det = 0.04 - 0.01 > 0
    cal = Calibration(k_cell=50.0, R_leads=0.05, cov=cov)
    from saltdb.electrochem.mc import _draw_calibration
    rng = np.random.default_rng(3)
    draws = np.array([[c.k_cell, c.R_leads] for c in (_draw_calibration(cal, rng, True) for _ in range(4000))])
    emp = np.cov(draws.T)
    assert np.allclose(emp, np.asarray(cov), rtol=0.1, atol=2e-3), emp


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} tests passed")
