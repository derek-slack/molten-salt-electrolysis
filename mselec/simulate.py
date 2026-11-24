"""Simulated lab run with known truth, in the same file format as real data.

Builds the steady-state surface compositions and overpotentials from an activity table (the same forward model the
round-trip checks use), then writes:
  run.csv, run_meta.json   the run, in the format io.load_run reads
  calib.csv                a reference-melt calibration consistent with the run's R_Omega
  config.json              ProcedureConfig with c_T
  truth.json               every input the simulation used, for comparison with the analysis

Model limits, stated so they are not mistaken for physics: the relaxation is a sqrt(t) followed by an exponential
tail with no double-layer or ohmic transient; the early cycles satisfy eq. 8 with eta_c = eta_tot/2 by construction;
x_b is fixed for the run (David Mebane: total Al is constant). A noise level adds Gaussian noise to V.

CLI:
  python simulate.py --table logs/act_table.npz --T-C 650 --c-T 3e4 --out sim_run
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import List, Optional, Sequence

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from saltdb.electrochem.runs import InterruptCycle, Run  # noqa: E402
from saltdb.electrochem.system import FARADAY, R_GAS, ProcedureConfig  # noqa: E402
from saltdb.electrochem.thermo_table import TableThermo  # noqa: E402


def forward_table(th: TableThermo, K_a: float, K_c: float, i: float, t: float, xb: float, T: float):
    """Steady state on the table: (eta_tot, x_a, x_c). Integrals by quad, surfaces by root-finding."""
    k = (1.0 - t) * R_GAS * T / (3.0 * FARADAY)
    Pb = float(th.phi(xb))
    pa = Pb + i / (3.0 * FARADAY * K_a)
    pc = Pb - i / (3.0 * FARADAY * K_c)
    try:
        xa = brentq(lambda x: float(th.phi(x)) - pa, xb, th.x_hi)
        xc = brentq(lambda x: float(th.phi(x)) - pc, th.x_lo, xb)
    except ValueError as e:
        raise ValueError(f"surface composition beyond the table (K too small or current too large): {e}")
    ea = k * quad(lambda s: float(th.dphi(s)) / s, xb, xa)[0]
    ec = k * quad(lambda s: float(th.dphi(s)) / s, xc, xb)[0]
    return ea + ec, xa, xc


def auto_K_a(th: TableThermo, xb: float, i: float, margin_frac: float) -> float:
    """K_a such that the surface drop is margin_frac of the table's available range (keeps the solve in range)."""
    Pb = float(th.phi(xb))
    plo, phi_hi = th.phi_range()
    margin = min(Pb - plo, phi_hi - Pb)
    return i / (3.0 * FARADAY * margin_frac * margin)


def build_specs(th, cfg, xb, T, area, I, t_true, K_a, Kc_list, R_tot, kappa, sigma_eta=0.0, rng=None):
    """Per-cycle specs: eta_tot, R, I, and tau chosen so that eq. 8 returns the G implied by t_true (eqs. 7-9)."""
    cT = cfg.c_T
    i = I / area
    alpha = 9.0 * FARADAY ** 2 * cT * xb / (R_GAS * T * kappa)
    G = (t_true / alpha) / (1.0 - t_true) ** 3
    dphi_b = float(th.dphi(xb))
    specs = []
    for Kc in Kc_list:
        eta, xa, xc = forward_table(th, K_a, Kc, i, t_true, xb, T)
        tau = G * cfg.C_relax * cT ** 2 * (9.0 * FARADAY ** 2 * xb * (eta / 2.0)) ** 2 / (
            dphi_b * (R_GAS * T * i) ** 2)
        specs.append(dict(eta_tot=eta, I=I, R=R_tot, tau=tau, K_c=Kc, x_a=xa, x_c=xc))
    return specs, alpha, G


def cycle_arrays(specs, cfg: ProcedureConfig, dt: float, per: float, on_s: float):
    n = len(specs)
    t = np.round(np.arange(int(round(n * per / dt))) * dt, 6)
    V = np.zeros_like(t)
    cycles: List[InterruptCycle] = []
    for c, sp in enumerate(specs):
        start = c * per
        ts = start + on_s
        on = (t >= start) & (t < ts)
        V[on] = sp["eta_tot"] + sp["I"] * sp["R"]
        off = (t >= ts) & (t < start + per)
        tau_t = t[off] - ts
        eta = sp["eta_tot"]
        V[off] = np.where(tau_t < cfg.tail_start_s, eta - 0.01 * np.sqrt(tau_t),
                          eta * np.exp(-(tau_t - cfg.tail_start_s) / sp["tau"]))
        cycles.append(InterruptCycle(t_star=ts, I_on=sp["I"]))
    return t, V, cycles


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True)
    ap.add_argument("--T-C", type=float, required=True)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--c-T", type=float, required=True, help="mol/m^3 (the value used to simulate)")
    ap.add_argument("--t-al", type=float, default=0.3, help="true transference number")
    ap.add_argument("--x-b", type=float, default=0.40, help="bath AlF3 mole fraction (eq. 0 variable)")
    ap.add_argument("--current", type=float, default=4.0, help="A")
    ap.add_argument("--area", type=float, default=1e-3, help="m^2")
    ap.add_argument("--K-a", type=float, help="anode K; default sets a 10% surface drop automatically")
    ap.add_argument("--Kc-scales", default="1.0,0.8,1.2,1.1", help="K_c,j = K_a * scale for each interrupt")
    ap.add_argument("--kappa", type=float, default=250.0, help="melt conductivity at the run T, S/m")
    ap.add_argument("--k-cell", type=float, default=10.0, help="cell constant, 1/m")
    ap.add_argument("--R-leads", type=float, default=0.05, help="Ohm")
    ap.add_argument("--noise-sd", type=float, default=0.0, help="V, Gaussian on every sample")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    th = TableThermo.from_npz(a.table, a.T_C, a.draw)
    if not (th.x_lo <= a.x_b <= th.x_hi):
        raise SystemExit(f"x_b = {a.x_b} outside the table [{th.x_lo:.3f}, {th.x_hi:.3f}]")
    if not th.in_liquid_window(a.x_b):
        raise SystemExit(f"x_b = {a.x_b} is outside the liquid window of this table")
    T = a.T_C + 273.15
    i = a.current / a.area
    K_a = a.K_a if a.K_a is not None else auto_K_a(th, a.x_b, i, 0.1)
    scales = [float(s) for s in a.Kc_scales.split(",")]
    Kc_list = [K_a * s for s in scales]
    R_tot = a.R_leads + a.k_cell / a.kappa
    cfg = ProcedureConfig(c_T=a.c_T, early_cycles=min(3, len(scales)))

    specs, alpha, G = build_specs(th, cfg, a.x_b, T, a.area, a.current, a.t_al, K_a, Kc_list, R_tot, a.kappa)
    t, V, cycles = cycle_arrays(specs, cfg, a.dt, 40.0, 10.0)
    rng = np.random.default_rng(a.seed)
    if a.noise_sd > 0:
        V = V + rng.normal(0.0, a.noise_sd, V.size)

    np.savetxt(os.path.join(a.out, "run.csv"), np.column_stack([t, V]), delimiter=",", header="t_s,V",
               comments="", fmt="%.9g")
    json.dump({"name": "simulated", "T_K": T, "x_b": a.x_b, "w_O": 0.0, "area_m2": a.area,
               "cycles": [{"t_star": c.t_star, "I_on": c.I_on} for c in cycles]},
              open(os.path.join(a.out, "run_meta.json"), "w"), indent=2)

    # reference-melt calibration: kappa_ref(T) varies with T (a constant would make the 1/kappa fit singular);
    # it equals the run's kappa at the run temperature, so R_Omega at the run is consistent with R_tot
    kref = lambda Tk: a.kappa * (1.0 + 0.002 * (Tk - T))
    with open(os.path.join(a.out, "calib.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["T_K", "R_ohm", "kappa_S_m"])
        for dT in (-20.0, -10.0, 10.0, 20.0):
            Tk = T + dT
            w.writerow([Tk, a.R_leads + a.k_cell / kref(Tk), kref(Tk)])
    json.dump({"c_T": a.c_T, "early_cycles": cfg.early_cycles}, open(os.path.join(a.out, "config.json"), "w"), indent=2)

    truth = {
        "t_Al": a.t_al, "D_Al": a.t_al / alpha, "G": G, "alpha": alpha, "c_T": a.c_T,
        "K_a": K_a, "K_c": Kc_list, "eta_tot": [s["eta_tot"] for s in specs],
        "x_a": [s["x_a"] for s in specs], "x_c": [s["x_c"] for s in specs],
        "R_ohm": R_tot, "kappa": a.kappa, "k_cell": a.k_cell, "R_leads": a.R_leads,
        "T_K": T, "x_b": a.x_b, "current_A": a.current, "area_m2": a.area,
        "noise_sd_V": a.noise_sd, "seed": a.seed, "table": os.path.abspath(a.table), "draw": a.draw,
        "model_limits": "sqrt(t)+exponential relaxation; no double layer; x_b fixed; eta_c = eta_tot/2 in eq. 8",
    }
    json.dump(truth, open(os.path.join(a.out, "truth.json"), "w"), indent=2)
    print(f"wrote {a.out}/: run.csv, run_meta.json, calib.csv, config.json, truth.json")
    print(f"truth: t_Al {a.t_al}, D_Al {truth['D_Al']:.3e} m^2/s, K_a {K_a:.4g}, "
          f"K_c {[round(k, 4) for k in Kc_list]}, eta_tot {[round(e, 5) for e in truth['eta_tot']]} V")
    return 0


if __name__ == "__main__":
    sys.exit(main())
