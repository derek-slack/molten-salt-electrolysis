#!/usr/bin/env python3
"""validate_electrochem.py - validate the inverse interrupt procedure on this machine.

Checks, in order:
  1. Table: loads at the requested temperature, Phi monotone, and ln a = 0 at the AlF3-saturated window edge
     (only if the window's rich edge is solid AlF3; otherwise reported as INFO).
  2. Calibration: R_Omega = R_leads + k_cell / kappa_ref(T) fit; WARN if the scatter exceeds --calib-rms-tol.
  3. Round trip on THIS table: a synthetic run built from known K_a, K_c,j and t_Al is analysed and must return them.
     This is the decisive check that the solver inverts the integrals it was built from.
  4. Lab run (optional, --run-csv): analyse it; per-interrupt results and flags are reported.
  5. Transference plausibility against the Hittorf bound in the note (informational; a WARN if t_Al exceeds it).

Inputs
  --table     activity table .npz (from jax_activity_table.py)
  --T-C       bath temperature, C (must match a table temperature)
  --draw      parameter draw in the table (default 0, nominal)
  --config    JSON of ProcedureConfig fields (c_T may come from --c-T instead)
  --calib     CSV with columns T_K,R_ohm,kappa_S_m (reference melt; kappa from Janz or measured)
  --run-csv   lab run, CSV with columns t_s,V
  --run-meta  lab run metadata JSON: {"T_K", "x_b", "w_O", "area_m2", "name",
              "cycles": [{"t_star": s, "I_on": A}, ...]}

Modes
  --selftest  write demo inputs (demo table, calibration, synthetic run) to a temporary directory (or --keep DIR) and
              validate them. Exercises the same code path as real inputs. Use it first to check the environment.

Outputs: printed report; --report writes JSON; --per-interrupt writes one CSV row per interrupt of the lab run.
Exit status 0 if no check FAILs, 1 otherwise.
"""

import argparse
import csv
import json
import os
import sys
import tempfile
import traceback

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # directory containing the saltdb package

from saltdb.electrochem import Calibration, ElectrochemicalSystem, ProcedureConfig, TableThermo  # noqa: E402
from saltdb.electrochem.runs import InterruptCycle, Run  # noqa: E402
from saltdb.electrochem.system import FARADAY, R_GAS  # noqa: E402

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"
HARD_FLAGS = {"K_c1_ne_K1", "eta_c_nonpositive", "cathode_out_of_table", "anode_out_of_table", "nonpositive_current"}
# the note's Hittorf plausibility bound: non-sodium share ~0.01 at x = 0.25, ~0.26 at x = 0.5 (Na-K melts)
HITTORF_X = np.array([0.25, 0.50])
HITTORF_NONNA = np.array([0.01, 0.26])


class Report:
    def __init__(self):
        self.items = []

    def add(self, check, status, detail, **values):
        self.items.append(dict(check=check, status=status, detail=detail, **values))
        print(f"[{status:4s}] {check}: {detail}")

    @property
    def failed(self):
        return any(it["status"] == FAIL for it in self.items)


# ------------------------------------------------------------------ input loaders
def load_config(path, c_T):
    cfg = json.load(open(path)) if path else {}
    if c_T is not None:
        cfg["c_T"] = c_T
    return ProcedureConfig(**cfg)


def load_calib(path):
    rows = list(csv.DictReader(open(path)))
    T = np.array([float(r["T_K"]) for r in rows])
    R = np.array([float(r["R_ohm"]) for r in rows])
    k = np.array([float(r["kappa_S_m"]) for r in rows])
    o = np.argsort(T)
    T, R, k = T[o], R[o], k[o]
    return T, R, (lambda Tq: float(np.interp(Tq, T, k)))


def load_run(csv_path, meta_path):
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    meta = json.load(open(meta_path))
    cycles = [InterruptCycle(t_star=float(c["t_star"]), I_on=float(c["I_on"]), Q=float(c.get("Q", 0.0)))
              for c in meta["cycles"]]
    return Run(t=data["t_s"], V=data["V"], cycles=cycles, T=float(meta["T_K"]),
               w_O=float(meta.get("w_O", 0.0)), x_b=float(meta["x_b"]), area=float(meta["area_m2"]),
               name=meta.get("name", ""))


# ------------------------------------------------------------------ forward model on the real table (round trip)
def forward_table(th, K_a, K_c, i, t, xb, T):
    """Steady-state forward map on the table: (eta_tot, x_a, x_c). Integrals by quad, surfaces by root-finding."""
    k = (1.0 - t) * R_GAS * T / (3.0 * FARADAY)
    Pb = float(th.phi(xb))
    pa = Pb + i / (3.0 * FARADAY * K_a)
    pc = Pb - i / (3.0 * FARADAY * K_c)
    try:
        xa = brentq(lambda x: float(th.phi(x)) - pa, xb, th.x_hi)
        xc = brentq(lambda x: float(th.phi(x)) - pc, th.x_lo, xb)
    except ValueError as e:
        raise ValueError(f"forward map: surface composition beyond the table (K too small): {e}")
    ea = k * quad(lambda s: float(th.dphi(s)) / s, xb, xa)[0]
    ec = k * quad(lambda s: float(th.dphi(s)) / s, xc, xb)[0]
    return ea + ec, xa, xc


def cycle_arrays(specs, cfg, dt=0.1, per=40.0, on_s=10.0):
    """Synthetic record: per cycle, on-current for on_s, then relaxation to the end of the cycle."""
    n = len(specs)
    t = np.round(np.arange(int(round(n * per / dt))) * dt, 6)
    V = np.zeros_like(t)
    cycles = []
    for c, sp in enumerate(specs):
        start = c * per
        ts = start + on_s
        on = (t >= start) & (t < ts)
        V[on] = sp["eta_tot"] + sp["I"] * sp["R"]
        off = (t >= ts) & (t < start + per)
        tau = t[off] - ts
        eta = sp["eta_tot"]
        V[off] = np.where(tau < cfg.tail_start_s, eta - 0.01 * np.sqrt(tau),
                          eta * np.exp(-(tau - cfg.tail_start_s) / sp["tau"]))
        cycles.append(InterruptCycle(t_star=ts, I_on=sp["I"]))
    return t, V, cycles


def synthetic_specs(th, cfg, xb, T, area, I, t_true, K_a, Kc_list, R_tot, kappa):
    """Specs whose early-cycle G (eq. 8) equals the G implied by t_true (eqs. 7-9), with eta_c = eta_tot/2."""
    cT = cfg.c_T
    i = I / area
    alpha = 9.0 * FARADAY ** 2 * cT * xb / (R_GAS * T * kappa)
    G = (t_true / alpha) / (1.0 - t_true) ** 3
    dphi_b = float(th.dphi(xb))
    specs = []
    for Kc in Kc_list:
        eta, _, _ = forward_table(th, K_a, Kc, i, t_true, xb, T)
        eta_c = eta / 2.0
        tau = G * cfg.C_relax * cT ** 2 * (9.0 * FARADAY ** 2 * xb * eta_c) ** 2 / (dphi_b * (R_GAS * T * i) ** 2)
        specs.append(dict(eta_tot=eta, I=I, R=R_tot, tau=tau))
    return specs


def write_run_files(outdir, specs, cfg, xb, T, area, name="synthetic"):
    t, V, cycles = cycle_arrays(specs, cfg)
    csv_path = os.path.join(outdir, "run.csv")
    np.savetxt(csv_path, np.column_stack([t, V]), delimiter=",", header="t_s,V", comments="", fmt="%.9g")
    meta_path = os.path.join(outdir, "run_meta.json")
    json.dump({"name": name, "T_K": T, "x_b": xb, "w_O": 0.0, "area_m2": area,
               "cycles": [{"t_star": c.t_star, "I_on": c.I_on} for c in cycles]}, open(meta_path, "w"), indent=2)
    return csv_path, meta_path


def write_calib_file(path, T, R, kf):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["T_K", "R_ohm", "kappa_S_m"])
        for t, r in zip(T, R):
            w.writerow([t, r, kf(t)])


def write_stand_in_calibration(path):
    """Stand-in calibration for round-trip-only runs without --calib: k_cell = 10 1/m, R_leads = 0.05 Ohm,
    kappa = 250 S/m at 650 C. The round trip is self-consistent with it, but R_Omega is not the cell's."""
    kf = lambda T: 250.0 * (1.0 + 0.002 * (T - 923.15))
    Ts = np.array([900.0, 920.0, 940.0, 960.0])
    write_calib_file(path, Ts, np.array([0.05 + 10.0 / kf(t) for t in Ts]), kf)
    return path


def write_demo_table(path, T_C=650.0, n=400):
    x = np.linspace(0.30, 0.55, n)
    meta = {"note": "selftest demo table: Gamma = 1, oxide-free, no window edges"}
    np.savez(path, x=x, T_C=np.array([T_C]), gamma=np.ones((1, 1, n)), lna=np.zeros((1, 1, n)),
             meta=json.dumps(meta))


# ------------------------------------------------------------------ checks
def check_table(args, rep):
    th = TableThermo.from_npz(args.table, args.T_C, args.draw)
    rep.add("table loads", PASS, f"T = {th.T_C} C, draw {args.draw}, x in [{th.x_lo:.3f}, {th.x_hi:.3f}], "
                                  f"{len(th.x)} points")
    mono = bool(np.all(np.diff(th.phi(th.x)) > 0))
    rep.add("Phi monotone", PASS if mono else FAIL, "Phi strictly increasing on the grid" if mono
            else "Phi is not monotone: Gamma <= 0 somewhere or a solver problem")
    x_edge = alf3_edge(args.table, args.draw, args.T_C)
    if x_edge is None or th.lna is None:
        rep.add("AlF3 saturation (reference state)", INFO,
                "no window edge is solid AlF3 in this table; the ln a = 0 check is skipped")
    else:
        lna_edge = float(np.interp(x_edge, th.x, th.lna))
        ok = abs(lna_edge) < 0.02
        rep.add("AlF3 saturation (reference state)", PASS if ok else WARN,
                f"ln a = {lna_edge:+.4f} at the AlF3-saturated edge x = {x_edge:.4f} (expected 0 with solid AlF3 "
                f"as reference)", ln_a_edge=lna_edge)
    return th


def alf3_edge(path, draw, T_C):
    Z = np.load(path, allow_pickle=True)
    if "edge_solid" not in Z.files:
        return None
    sel = ((np.asarray(Z["edge_draw"], int) == draw) & (np.abs(np.asarray(Z["edge_T_C"], float) - T_C) < 1e-6)
           & (np.asarray(Z["edge_side"]).astype(str) == "high") & (np.asarray(Z["edge_state"]).astype(str) == "ok"))
    for x, s in zip(np.asarray(Z["edge_x"], float)[sel], np.asarray(Z["edge_solid"]).astype(str)[sel]):
        if s.upper().startswith("ALF3B") and np.isfinite(x):
            return float(x)
    return None


def check_calibration(args, rep):
    T, R, kf = load_calib(args.calib)
    system = ElectrochemicalSystem({args.T_C: None})
    cal = system.calibrate(T, R, kf, source=args.calib)
    if not np.isfinite(cal.resid_rms):
        rep.add("calibration", INFO, f"{cal.n_points} points: no scatter estimate (needs >= 3 temperatures)",
                k_cell=cal.k_cell, R_leads=cal.R_leads)
    elif cal.resid_rms > args.calib_rms_tol:
        rep.add("calibration scatter", WARN, f"rms residual {cal.resid_rms:.2e} Ohm exceeds {args.calib_rms_tol:g}",
                resid_rms=cal.resid_rms)
    else:
        rep.add("calibration scatter", PASS, f"rms residual {cal.resid_rms:.2e} Ohm over {cal.n_points} points",
                resid_rms=cal.resid_rms)
    if cal.k_cell <= 0 or cal.R_leads < 0:
        rep.add("calibration sign", FAIL, f"k_cell = {cal.k_cell:.4g}, R_leads = {cal.R_leads:.4g}: unphysical")
    return cal, kf


def check_round_trip(th, cfg, cal, kf, args, rep):
    """Known K_a, K_c,j and t_Al on this table; the analysis must return them."""
    T, xb, area, I = args.T_C + 273.15, args.rt_x_b, args.rt_area, args.rt_current
    kappa = kf(T)
    R_tot = cal.R_leads + cal.k_cell / kappa
    i = I / area
    Pb = float(th.phi(xb))
    plo, phi_hi = th.phi_range()
    margin = min(Pb - plo, phi_hi - Pb)
    K_a = i / (3.0 * FARADAY * args.rt_margin_frac * margin)  # surface drop = 10% of the available margin
    Kc_true = [K_a, 0.8 * K_a, 1.2 * K_a, 1.1 * K_a]
    t_true = args.rt_t
    specs = synthetic_specs(th, cfg, xb, T, area, I, t_true, K_a, Kc_true, R_tot, kappa)
    t, V, cycles = cycle_arrays(specs, cfg)
    run = Run(t=t, V=V, cycles=cycles, T=T, w_O=0.0, x_b=xb, area=area, name="round-trip")
    system = ElectrochemicalSystem({args.T_C: th}, cfg, cal)
    try:
        out = system.analyze(run)
    except Exception as e:
        rep.add("round trip", FAIL, f"analysis raised: {e}")
        return
    dt_ = abs(system.t_Al - t_true)
    rep.add("round trip: t_Al", PASS if dt_ < 1e-4 else FAIL,
            f"true {t_true:.6f}, recovered {system.t_Al:.6f} (|diff| {dt_:.1e}, tol 1e-4)")
    rel = [abs(r.K_c / Kt - 1.0) if r.K_c is not None else np.inf for r, Kt in zip(out, Kc_true)]
    worst = float(np.max(rel))
    rep.add("round trip: K_c,j", PASS if worst < args.rt_tol_K else FAIL,
            f"{len(out)} interrupts, worst relative error {worst:.2e} (tol {args.rt_tol_K:g}); "
            f"K_1 relative error {abs(system.K_1 / K_a - 1):.2e}", worst_rel=worst)
    if any(r.flags for r in out):
        rep.add("round trip: flags", WARN, f"unexpected flags {[r.flags for r in out]}")


def check_lab_run(th, cfg, cal, args, rep):
    run = load_run(args.run_csv, args.run_meta)
    if abs(run.T - (args.T_C + 273.15)) > 0.01:
        rep.add("lab run temperature", FAIL, f"run T = {run.T} K, table at {args.T_C} C")
        return None
    system = ElectrochemicalSystem({args.T_C: th}, cfg, cal)
    try:
        out = system.analyze(run)
    except Exception as e:
        rep.add("lab run analysis", FAIL, f"analysis raised: {e}", traceback=traceback.format_exc())
        return None
    rep.add("lab run: transference", PASS if 0.0 <= system.t_Al <= 1.0 else FAIL,
            f"t_Al = {system.t_Al:.4f}, D_Al = {system.D_Al:.3e} m^2/s, kappa = {system.kappa:.4g} S/m",
            t_Al=system.t_Al, D_Al=system.D_Al, kappa=system.kappa)
    hard = [(r.j, r.flags) for r in out if set(r.flags) & HARD_FLAGS]
    soft = [(r.j, r.flags) for r in out if r.flags and not set(r.flags) & HARD_FLAGS]
    if hard:
        rep.add("lab run: solver flags", FAIL, f"hard flags on interrupts {hard}")
    elif soft:
        rep.add("lab run: solver flags", WARN, f"soft flags on interrupts {soft}")
    else:
        rep.add("lab run: solver flags", PASS, f"no flags on {len(out)} interrupts")
    return system, out, run


def check_transference_bound(system, run, rep):
    x = run.x_b
    if not (HITTORF_X[0] <= x <= HITTORF_X[1]):
        rep.add("transference vs Hittorf bound", INFO,
                f"x_b = {x:.3f} is outside the note's 0.25-0.50 range; no bound applied")
        return
    bound = float(np.interp(x, HITTORF_X, HITTORF_NONNA))
    ok = system.t_Al <= bound
    rep.add("transference vs Hittorf bound", PASS if ok else WARN,
            f"t_Al = {system.t_Al:.4f} vs non-sodium share bound {bound:.3f} at x = {x:.3f} "
            f"(Na-K melts; a plausibility check only)")


def write_per_interrupt(path, out):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["j", "i_A_m2", "V_on_V", "eta_tot_V", "eta_a_V", "eta_c_V", "R_ohm", "tau_s", "K_c", "x_a", "x_c",
                    "flags"])
        for r in out:
            w.writerow([r.j, r.i_j, r.V_on, r.eta_tot, r.eta_a, r.eta_c, r.R_ohm, r.tau, r.K_c, r.x_a, r.x_c,
                        ";".join(r.flags)])


# ------------------------------------------------------------------ driver
def run_validation(args):
    print(f"validate_electrochem: table {args.table} (T {args.T_C} C, draw {args.draw})")
    rep = Report()
    cfg = load_config(args.config, args.c_T)
    if cfg.c_T is None:
        raise SystemExit("c_T is required (config 'c_T' or --c-T): it is a listed gap in the note")
    th = check_table(args, rep)
    if args.calib:
        cal, kf = check_calibration(args, rep)
    else:
        args.calib = write_stand_in_calibration(os.path.join(tempfile.mkdtemp(prefix="validate_ec_"),
                                                             "stand_in_calib.csv"))
        cal, kf = check_calibration(args, rep)
        rep.add("calibration source", WARN, "no --calib given: stand-in calibration used (k_cell 10 1/m, "
                "R_leads 0.05 Ohm, kappa 250 S/m at 650 C). The round trip tests the solver only, not R_Omega.")
    check_round_trip(th, cfg, cal, kf, args, rep)
    if args.run_csv:
        res = check_lab_run(th, cfg, cal, args, rep)
        if res is not None:
            system, out, run = res
            check_transference_bound(system, run, rep)
            if args.per_interrupt:
                write_per_interrupt(args.per_interrupt, out)
                print(f"wrote {args.per_interrupt}")
    else:
        rep.add("lab run", INFO, "no --run-csv given: lab-run checks skipped")
    counts = {s: sum(it["status"] == s for it in rep.items) for s in (PASS, WARN, FAIL, INFO)}
    print("summary: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    if args.report:
        json.dump({"summary": counts, "items": rep.items}, open(args.report, "w"), indent=2, default=float)
        print(f"wrote {args.report}")
    return 1 if rep.failed else 0


def selftest(args):
    if args.table:
        raise SystemExit("--selftest builds its own demo table and must be run without --table. "
                         "To test a real table use --round-trip-only --table FILE --T-C T.")
    outdir = args.keep or tempfile.mkdtemp(prefix="validate_electrochem_")
    os.makedirs(outdir, exist_ok=True)
    print(f"selftest: writing demo inputs to {outdir}")
    table = os.path.join(outdir, "demo_table.npz")
    write_demo_table(table, T_C=650.0)
    calib = os.path.join(outdir, "calib.csv")
    kf = lambda T: 250.0 * (1.0 + 0.002 * (T - 923.15))
    write_calib_file(calib, np.array([900.0, 920.0, 940.0, 960.0]),
                     np.array([0.05 + 10.0 / kf(t) for t in [900.0, 920.0, 940.0, 960.0]]), kf)
    cfgp = os.path.join(outdir, "config.json")
    json.dump({"c_T": 3000.0, "early_cycles": 3}, open(cfgp, "w"))
    th = TableThermo.from_npz(table, 650.0, 0)
    cfg = ProcedureConfig(c_T=3000.0, early_cycles=3)
    cal = ElectrochemicalSystem({650.0: th}).calibrate(*load_calib(calib)[:2], load_calib(calib)[2])
    T = 650.0 + 273.15
    R_tot = cal.R_leads + cal.k_cell / kf(T)
    K_a = (4.0 / 1e-3) / (3.0 * FARADAY * 0.1 * min(float(th.phi(0.40)) - th.phi_range()[0],
                                                      th.phi_range()[1] - float(th.phi(0.40))))
    specs = synthetic_specs(th, cfg, 0.40, T, 1e-3, 4.0, 0.3, K_a,
                            [K_a, 0.8 * K_a, 1.2 * K_a, 1.1 * K_a], R_tot, kf(T))
    csv_path, meta_path = write_run_files(outdir, specs, cfg, 0.40, T, 1e-3)
    args.table, args.T_C, args.draw = table, 650.0, 0
    args.config, args.calib, args.c_T = cfgp, calib, None
    args.run_csv, args.run_meta = csv_path, meta_path
    args.report = args.report or os.path.join(outdir, "report.json")
    args.per_interrupt = os.path.join(outdir, "per_interrupt.csv")
    rc = run_validation(args)
    print("selftest " + ("PASSED" if rc == 0 else "FAILED"))
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table")
    ap.add_argument("--T-C", type=float)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--config")
    ap.add_argument("--c-T", type=float)
    ap.add_argument("--calib")
    ap.add_argument("--run-csv")
    ap.add_argument("--run-meta")
    ap.add_argument("--calib-rms-tol", type=float, default=1e-3, help="Ohm")
    ap.add_argument("--rt-tol-K", type=float, default=2e-3, help="relative tolerance on K in the round trip")
    ap.add_argument("--rt-t", type=float, default=0.3, help="t_Al used for the round trip")
    ap.add_argument("--rt-x-b", type=float, default=0.40, help="bulk x for the round trip")
    ap.add_argument("--rt-current", type=float, default=4.0, help="A")
    ap.add_argument("--rt-area", type=float, default=1e-3, help="m^2")
    ap.add_argument("--rt-margin-frac", type=float, default=0.1)
    ap.add_argument("--report")
    ap.add_argument("--per-interrupt")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--round-trip-only", action="store_true",
                    help="validate a real table only: table check + round trip (calibration optional)")
    ap.add_argument("--keep", help="with --selftest: directory to keep the demo files in")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest(args)
    if args.round_trip_only:
        if not (args.table and args.T_C is not None):
            ap.error("--round-trip-only needs --table and --T-C")
        args.run_csv = args.run_meta = None
        return run_validation(args)
    missing = [n for n, v in [("--table", args.table), ("--T-C", args.T_C), ("--calib", args.calib)] if v is None]
    if missing:
        ap.error("required: " + ", ".join(missing) + " (or --selftest)")
    if bool(args.run_csv) != bool(args.run_meta):
        ap.error("--run-csv and --run-meta go together")
    return run_validation(args)


if __name__ == "__main__":
    sys.exit(main())
