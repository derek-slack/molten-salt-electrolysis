"""Why do forward solves fail (max_steps) at finite-difference perturbations of a point that solves?

For each pulse, at the constant-D fit (fit_elt_dshape.py --n-beta 0 CSV), solve the relaxation with:
  base     the fit's settings (Kvaerno5, rtol 1e-9, atol 1e-13, max_steps 100k)
  D+ D-    D_eff * exp(+-h), as in the fit's Jacobian (h = 1e-5)
  d+ d-    delta * exp(+-h)
  rtol7    rtol 1e-7, atol 1e-11            (are the tolerances tighter than the data need?)
  rtol6    rtol 1e-6, atol 1e-10
  kv3      Kvaerno3 at the base tolerances   (lower order: less sensitive to a non-smooth right-hand side)
  smooth   Gamma(x) resampled by a monotone cubic (PCHIP) on a 10x finer grid, so Phi'' is (nearly) continuous;
           same physics, smoother right-hand side
and report, per solve: success, steps (accepted / rejected), seconds, the composition range reached (surface and
whole layer) against the table and liquid window, Gamma at the extremes, and the largest voltage difference from
base (mV). Each pulse runs in its own process on one CPU core.

Reading it
  base near max_steps, and D+/D-/d+/d- failing         -> failures are step-count overflow of an expensive solve
  smooth or kv3 with far fewer (rejected) steps         -> the kinks in Phi'' (linear Gamma table) drive the steps
  rtol7/rtol6 far fewer steps, dV << 1 mV               -> tolerances can be loosened
  x reaching the table edge / Gamma near 0              -> the trajectory enters the ill-posed (spinodal) band

Usage (from the repository root):
  $JPY -u saltdb/electrochem/diag_solver.py "runs/RUN-A/run_a_interrupts.csv.gz" \
      --fit "runs/RUN-A/run_a_interrupts_dshape_n0_par.csv" \
      --first-fit logs/fit_run_a_p1_655.csv --table logs/act_table.npz --T-C 655 --x-b 0.44 \
      --c-T 3.0e4 --area 30e-4 --pulses 1,3,5
"""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_here, "..", "electrochem"), _here):  # works from saltdb/diagnostics or saltdb/electrochem
    if os.path.isfile(os.path.join(_p, "fit_elt.py")):
        sys.path.insert(0, os.path.abspath(_p))
        break
from fit_elt import parse_pulses, window_arrays  # noqa: E402

VARIANTS = ["base", "D+", "D-", "d+", "d-", "rtol7", "rtol6", "kv3", "smooth"]


def _install_capture():
    """Wrap diffrax.diffeqsolve: no exception on failure (throw=False), optional overrides, keep the solution."""
    import diffrax
    if getattr(diffrax.diffeqsolve, "_captured", False):
        return
    orig = diffrax.diffeqsolve
    CAP = {}

    def wrapped(*args, **kw):
        kw["throw"] = False
        if CAP.get("max_steps"):
            kw["max_steps"] = CAP["max_steps"]
        if CAP.get("solver") is not None:
            args = (args[0], CAP["solver"]) + tuple(args[2:])
        sol = orig(*args, **kw)
        CAP["sol"] = sol
        return sol

    wrapped._captured, wrapped.CAP = True, CAP
    diffrax.diffeqsolve = wrapped


def run_pulse(job):
    """All variants for one pulse (in a worker process). Returns a list of dicts."""
    _install_capture()
    import diffrax
    import jax
    import jax.numpy as jnp
    from scipy.interpolate import PchipInterpolator
    import transient_fit as TF
    E = TF.E
    CAP = diffrax.diffeqsolve.CAP

    k, w, cfg = job["pulse"], job["win"], job["cfg"]
    xk, gk = cfg["xk"], cfg["gk"]
    xs = np.linspace(xk[0], xk[-1], (len(xk) - 1) * 10 + 1)
    models = {}

    def model(kind):
        if kind not in models:
            x, g = (xs, PchipInterpolator(xk, gk)(xs)) if kind == "smooth" else (xk, gk)
            models[kind] = TF.TransientModel(x, g, T_C=cfg["T_C"], x_b=cfg["x_b"], area=cfg["area"], c_T=cfg["c_T"],
                                             t_al=cfg["t_al"], n_z=cfg["n_z"], t_end=cfg["t_end"], offset=False)
        return models[kind]

    t_all = np.concatenate([[0.0], w["t"]])
    th0 = {"R": 0.1, "D_eff": job["D_eff"], "delta": job["delta"]}
    h = 1e-5
    x_lo, x_hi = cfg["x_lo"], cfg["x_hi"]
    gam = lambda x: float(np.interp(x, xk, gk))
    out, V_base = [], None
    for var in VARIANTS:
        th = dict(th0)
        kind = "smooth" if var == "smooth" else "base"
        m = model(kind)
        fs = m.fs
        fs.rtol, fs.atol = {"rtol7": (1e-7, 1e-11), "rtol6": (1e-6, 1e-10)}.get(var, (1e-9, 1e-13))
        CAP["solver"] = diffrax.Kvaerno3() if var == "kv3" else None
        CAP["max_steps"] = cfg["max_steps"]
        if var in ("D+", "D-"):
            th["D_eff"] *= np.exp(h if var == "D+" else -h)
        if var in ("d+", "d-"):
            th["delta"] *= np.exp(h if var == "d+" else -h)
        thi = dict(th, i_on=w["i_on"])
        t0 = time.perf_counter()
        X = fs.solve(thi, t_eval=jnp.asarray(t_all))
        jax.block_until_ready(X)
        sec = time.perf_counter() - t0
        sol = CAP["sol"]
        st = {s: int(np.asarray(v)) for s, v in sol.stats.items() if s in ("num_steps", "num_accepted_steps",
                                                                          "num_rejected_steps")}
        ok = bool(np.asarray(sol.result == diffrax.RESULTS.successful))
        p = m.net._theta_full(thi)
        p["i_on"] = w["i_on"]
        S, xb = cfg["S"], cfg["x_b"]
        xc, xa = xb + S * np.asarray(X["Xc"]), xb + S * np.asarray(X["Xa"])
        fin = lambda a: a[np.isfinite(a)]
        xmin = float(fin(xc).min()) if fin(xc).size else np.nan
        xmax = float(fin(xa).max()) if fin(xa).size else np.nan
        V = np.asarray(E.v_off(m.cell, X, p))[1:]
        if var == "base":
            V_base = V
        dV = float(np.nanmax(np.abs(V - V_base))) * 1e3 if (V_base is not None and ok) else np.nan
        out.append(dict(pulse=k, variant=var, ok=ok, steps=st.get("num_steps"), accepted=st.get("num_accepted_steps"),
                        rejected=st.get("num_rejected_steps"), seconds=round(sec, 1),
                        x_c_surf0=float(xc[0, -1]), x_min=xmin, x_max=xmax, gamma_at_xmin=gam(xmin),
                        gamma_at_xmax=gam(xmax), below_x_lo=bool(xmin < x_lo), above_x_hi=bool(xmax > x_hi),
                        dV_max_mV=dV))
        print(f"  pulse {k} {var:>6}: ok={ok} steps={st.get('num_steps')} rejected={st.get('num_rejected_steps')} "
              f"{sec:.1f} s", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--fit", required=True, help="constant-D fit CSV (fit_elt_dshape.py --n-beta 0)")
    ap.add_argument("--first-fit", required=True, help="pulse-1 fit CSV (for t_al)")
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--table", required=True)
    ap.add_argument("--edges-table")
    ap.add_argument("--T-C", type=float, required=True)
    ap.add_argument("--x-b", type=float, required=True)
    ap.add_argument("--c-T", type=float, required=True)
    ap.add_argument("--area", type=float, required=True)
    ap.add_argument("--pulses", default="1,3,5", help="pulses to diagnose")
    ap.add_argument("--fit-pulses", default="1-5", help="pulses of the fit (sets t_end, as in the fit)")
    ap.add_argument("--max-steps", type=int, default=100_000)
    ap.add_argument("--t-start", type=float, default=0.05)
    ap.add_argument("--bin", type=int, default=25)
    ap.add_argument("--n-z", type=int, default=41)
    a = ap.parse_args(argv)

    P1 = pd.read_csv(a.first_fit).set_index("pulse").loc[a.first]
    t_al = float(P1["t_al"])
    P = pd.read_csv(a.fit)
    if "holdout" in P:
        P = P[P["holdout"] != True]  # noqa: E712
    P = P.set_index("pulse")
    D_eff = float(P["D_Al0"].iloc[0]) * (1 - t_al)

    Z = np.load(a.table, allow_pickle=True)
    Ts = np.asarray(Z["T_C"], float)
    kT = int(np.argmin(np.abs(Ts - a.T_C)))
    xk, gk = np.asarray(Z["x"], float), np.asarray(Z["gamma"], float)[0, kT]
    Ze = np.load(a.edges_table or a.table, allow_pickle=True)
    ed = ({str(s): float(x) for tc, s, x in zip(Ze["edge_T_C"], Ze["edge_side"], Ze["edge_x"])
           if abs(float(tc) - a.T_C) < 1e-6} if "edge_T_C" in Ze.files else {})

    d = pd.read_csv(a.file)
    wins = {k: window_arrays(d[d.pulse == k], a.area, a.t_start, a.bin) for k in parse_pulses(a.fit_pulses)}
    t_end = max(w["t_end"] for w in wins.values()) + 1.0
    cfg = dict(xk=xk, gk=gk, T_C=a.T_C, x_b=a.x_b, area=a.area, c_T=a.c_T, t_al=t_al, n_z=a.n_z, t_end=t_end,
               max_steps=a.max_steps, S=1e-3, x_lo=ed.get("low", np.nan), x_hi=ed.get("high", np.nan))
    pulses = parse_pulses(a.pulses)
    jobs = []
    for k in pulses:
        w = wins[k] if k in wins else window_arrays(d[d.pulse == k], a.area, a.t_start, a.bin)
        delta = float(P.loc[k, "delta_c_m"]) if k in P.index else float(P["delta_c_m"].mean())
        jobs.append(dict(pulse=k, win={"t": w["t"], "i_on": w["i_on"]}, cfg=cfg, D_eff=D_eff, delta=delta))
    print(f"table x {xk[0]:.4f}-{xk[-1]:.4f}, liquid window {cfg['x_lo']:.4f}-{cfg['x_hi']:.4f}; D_eff {D_eff:.4g}; "
          f"pulses {pulses}; variants {VARIANTS}; one process per pulse", flush=True)

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=len(jobs), mp_context=mp.get_context("spawn")) as pool:
        rows = [r for res in pool.map(run_pulse, jobs) for r in res]
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(f"\n{time.time() - t0:.0f} s in all (seconds per solve include compiling for the first solve of each "
          f"setting: base, rtol7, rtol6, kv3, smooth)\n")
    print(R.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    out = os.path.join("logs", "diag_solver.csv") if os.path.isdir("logs") else "diag_solver.csv"
    R.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()