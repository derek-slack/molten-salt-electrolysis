#!/usr/bin/env python3
"""
score_objective.py - rank baths by the thermodynamic current window (deterministic, no transport estimates).

Assumption: the bulk does not deplete (AlF3 is topped up), so the window W is not the objective. What limits the
operating current is how far each electrode surface can move from the bulk before a solid forms, measured in the
Kirchhoff variable Phi (K and R note eqs. 1b, 3). For one alkali mix (the other salts in fixed ratios), the AlF3
level is an operating choice; the best one is the Phi-midpoint of the liquid interval, where both electrodes have
the same margin. The score is that margin:

    dPhi* = [Phi(x_hi) - Phi(x_lo)] / 2,   at x* = Phi-midpoint

i_max = 3F K dPhi* with K = c_T D_Al / delta: transport (t_Al, kappa, D) and the cell (delta) are NOT included.
kappa at x* is printed for information only.

For each bath (only its alkali mix matters; its own AlF3 level is reported for reference):
  * liquid interval on its line at T_op: coarse scan of x_AlF3 + bisection, bo_pool's driving-force test
    (works even when the bath as given is not liquid)
  * ln a_AlF3 = (mu_Al + 3 mu_F)/RT of the liquid along the interval -> Gamma -> Phi
  * x*, dPhi*, superheat at x*, and dPhi_c / dPhi_a at the bath's own AlF3 level if it lies in the interval

    $PY saltdb/optimization/score_objective.py --config Data/YAMLs/bo_config_v2.yaml --units wt --top 20 \
        --current "AlF3=50,KF=40,LiF=5,NaF=5" [--bath "B1:AlF3=55,KF=30,NaF=10,LiF=5"] [--proposal FILE]

Shortlist = CURRENT + --bath + proposal.csv rows + the --top N pool baths by mean W in bo_runs/<tag>/ensemble.npz.
Output: printed table + bo_runs/<tag>/objective_table.csv. Nominal database, no parameter draws.
"""
import argparse
import csv
import multiprocessing as mp
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from saltdb.core import bo_pool as bp
from saltdb.core import fit_multi as fm
from saltdb.core import salt_window_bo as bo
from saltdb.electrochem import bath_objective as ob

MOLAR_MASS = {"NaF": 41.988, "LiF": 25.939, "AlF3": 83.977, "KF": 58.097, "NaCl": 58.443, "MgF2": 62.302}
_S = {}


# ------------------------------------------------------------------ pure helpers (tested without pycalphad)
def phi_line(x, mu, T_K):
    """(x ascending, Phi) along the line from mu_AlF3 (J/mol)."""
    o = np.argsort(x)
    x, lna = np.asarray(x, float)[o], np.asarray(mu, float)[o] / (ob.R * T_K)
    return x, ob.phi_table(x, lna)[1]


def liquid_interval(ok_x, xs, x_b, n_bisect):
    """Liquid interval along the line. ok_x(x) -> (True/False/None, solid). Coarse scan on xs; take the interval that
    contains x_b (else the widest); refine both edges by bisection. Returns (x_lo, solid_lo, x_hi, solid_hi) or None."""
    res = [ok_x(x) for x in xs]
    liq = np.array([r[0] is not None and bool(r[0]) for r in res])
    if not liq.any():
        return None
    runs, i = [], 0
    while i < len(xs):
        if liq[i]:
            j = i
            while j + 1 < len(xs) and liq[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    inside = [r for r in runs if xs[r[0]] <= x_b <= xs[r[1]]]
    i, j = inside[0] if inside else max(runs, key=lambda r: xs[r[1]] - xs[r[0]])

    def refine(a, b, sol):                         # a liquid, b not liquid
        for _ in range(n_bisect):
            mid = 0.5 * (a + b)
            ok, top = ok_x(mid)
            if ok is None:
                break
            if ok:
                a = mid
            else:
                b, sol = mid, top
        return a, sol
    x_lo, s_lo = refine(xs[i], xs[i - 1], res[i - 1][1]) if i > 0 else (xs[0], "liquid to the scan end")
    x_hi, s_hi = refine(xs[j], xs[j + 1], res[j + 1][1]) if j < len(xs) - 1 else (xs[-1], "liquid to the scan end")
    return x_lo, s_lo, x_hi, s_hi


# ------------------------------------------------------------------ thermodynamics (needs the compiled melt)
def mu_alf3(m, n, T):
    from pycalphad import equilibrium, variables as v
    conds = m.conditions(n)
    conds.update({v.T: float(T), v.P: 101325, v.N: 1})
    pd = getattr(m, "pdens", None)
    eq = equilibrium(m.dbf, m.comps, ["LIQUID"], conds, model=m.models, phase_records=m.prf, parameters=m.params,
                     **({"calc_opts": {"pdens": pd}} if pd else {})).squeeze()
    mu = dict(zip([str(c) for c in eq.component.values], np.atleast_1d(eq.MU.values)))
    nl = sum(1 for p, a in zip(np.atleast_1d(eq.Phase.values), np.atleast_1d(eq.NP.values))
             if str(p) == "LIQUID" and a > 1e-6)
    if bo.STABILITY_CHECK:
        eq, mu, nl = m._stabilize(eq, mu, nl, conds, T, n)
    val = mu.get("AL", np.nan) + 3 * mu.get("F", np.nan)
    return float(val) if nl > 0 and np.isfinite(val) else np.nan


def _task(j):
    bo.SALTS = list(_S["melt"].salts)
    r = score_line(_S["melt"], _S["comps"][j], _S["salts"], _S["T"], _S["offv"], _S["bisect"], _S["n_line"],
                   _S["x_scan"], _S["x_step"])
    r["j"] = j
    return r


def score_line(m, c0, salts, T, offv, n_bisect=6, n_line=17, x_scan=(0.30, 0.62), x_step=0.005, superheat=True):
    """dPhi* and its details for the alkali mix of c0 (also used by bo_pool's objective 'dphi'). Never raises."""
    xb = float(c0[salts.index("AlF3")])
    r = dict(x_b=xb)
    comp_at = lambda x: bp.path_comp(c0, salts, (xb - x) / (1.0 - x))     # same alkali mix, AlF3 fraction x
    try:
        ok_x = lambda x: bp.liquid_ok(m, comp_at(x), T, offv)
        xs_scan = np.arange(x_scan[0], x_scan[1] + 1e-9, x_step)
        iv = liquid_interval(ok_x, xs_scan, xb, n_bisect)
        if iv is None:
            r.update(status="no liquid interval on this line at T_op")
            return r
        x_lo, s_lo, x_hi, s_hi = iv
        eps = 1e-4
        xs = np.linspace(x_lo + eps, x_hi - eps, n_line)
        mus = np.array([mu_alf3(m, comp_at(x), T) for x in xs])
        ok = np.isfinite(mus)
        if ok.sum() < 5:
            r.update(status="mu failed", x_lo=x_lo, x_hi=x_hi)
            return r
        xl, phi = phi_line(xs[ok], mus[ok], T)
        half = 0.5 * (phi[-1] - phi[0])
        x_star = float(np.interp(phi[0] + half, phi, xl))
        in_win = x_lo <= xb <= x_hi
        p_b = float(np.interp(xb, xl, phi)) if in_win else np.nan
        tl = m.liquidus(comp_at(x_star), T - 60.0, T + 60.0) if superheat else np.nan
        cs = {s: float(v) for s, v in comp_at(x_star).items()}
        k_star, _, notes = ob.kappa_prior(cs, T)
        r.update(status="ok", x_lo=x_lo, solid_lo=s_lo, x_hi=x_hi, solid_hi=s_hi, width_x=x_hi - x_lo,
                 dPhi_half=half, x_star=x_star,
                 dPhi_c_at_xb=(p_b - phi[0]) if in_win else np.nan, dPhi_a_at_xb=(phi[-1] - p_b) if in_win else np.nan,
                 superheat_star=(T - tl) if np.isfinite(tl) else np.nan, kappa_star=k_star / 100,
                 n_mu_failed=int((~ok).sum()), notes="; ".join(notes),
                 **{f"xstar_{s}": v for s, v in cs.items()})
    except Exception as e:                                # report, never hide
        r.update(status=f"error: {type(e).__name__}: {e}")
    return r


def parse_bath(s, salts, units):
    amt = {kv.split("=")[0].strip(): float(kv.split("=")[1]) for kv in s.split(",")}
    bad = [k for k, v in amt.items() if k not in salts and v > 0]
    if bad:
        raise SystemExit(f"bath contains {bad}, not in this config's salts {salts}")
    mol = {k: amt.get(k, 0.0) / (MOLAR_MASS[k] if units == "wt" else 1.0) for k in salts}
    tot = sum(mol.values())
    return np.array([mol[k] / tot for k in salts])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--current", help='e.g. "AlF3=50,KF=40,LiF=5,NaF=5"')
    ap.add_argument("--units", choices=["wt", "mol"], default="mol")
    ap.add_argument("--bath", action="append", default=[], help='"NAME:KF=..,NaF=..,..." (same --units)')
    ap.add_argument("--proposal", help="default: bo_runs/<tag>/proposal.csv if it exists")
    ap.add_argument("--top", type=int, default=20, help="top N pool baths by mean W from ensemble.npz (0: none)")
    ap.add_argument("--x-scan", type=float, nargs=2, default=(0.30, 0.62), help="AlF3 range scanned on each line")
    ap.add_argument("--x-step", type=float, default=0.005)
    ap.add_argument("--n-line", type=int, default=17, help="points along the interval for ln a_AlF3")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfg = bp.load_config(args.config)
    salts = list(cfg["salts"])
    out = Path("bo_runs") / cfg["tag"]
    names, comps = [], []
    if args.current:
        names.append("CURRENT"); comps.append(parse_bath(args.current, salts, args.units))
    for b in args.bath:
        nm, spec = b.split(":", 1)
        names.append(nm); comps.append(parse_bath(spec, salts, args.units))
    prop = Path(args.proposal) if args.proposal else out / "proposal.csv"
    if prop.exists():
        for i, r in enumerate(csv.DictReader(open(prop))):
            names.append(f"P{i + 1}"); comps.append(np.array([float(r[s]) for s in salts]))
    ens = out / "ensemble.npz"
    if args.top and ens.exists():
        z = np.load(ens, allow_pickle=True)
        if [str(s) for s in z["salts"]] != salts:
            raise SystemExit("ensemble salts differ from the config's")
        W = np.asarray(z["W_adj"], float)
        wp = out / "weights.npy"
        w = np.load(wp) if wp.exists() else np.ones(W.shape[0])
        w = w / w.sum()
        mW = np.nansum(W * w[:, None], 0)
        for j in np.argsort(-mW)[:args.top]:
            names.append(f"pool{j}"); comps.append(np.asarray(z["pool"][j], float))
    if not comps:
        raise SystemExit("no baths: give --current, --bath, a proposal.csv or an ensemble with --top")

    db_yaml = yaml.safe_load(open(cfg["yaml"]))
    bo.T_SCAN_C = (cfg["T_op_C"] - 60.0, cfg["T_op_C"] + 60.0)
    bo.PDENS = cfg["pdens"]
    extra, unk, offs, _, _ = bp.build_unknowns(cfg, db_yaml)
    t0 = time.time()
    melts = fm.setup_melts(db_yaml, extra, [{"n": {s: float(v) for s, v in zip(salts, comps[0])}}], unk, offs)
    melt = list(melts.values())[0]
    melt.set_params(np.array([u[2] for u in unk], float))          # nominal database values
    print(f"model ready in {time.time() - t0:.0f} s; {len(comps)} baths; T_op {cfg['T_op_C']} C; nominal parameters")
    _S.update(melt=melt, salts=salts, T=cfg["T_op_C"] + 273.15, offv=np.zeros(2 * len(offs)), comps=comps,
              bisect=cfg["bisect"] + 2, n_line=args.n_line, x_scan=args.x_scan, x_step=args.x_step)
    mp.set_start_method("fork", force=True)
    t0 = time.time()
    with Pool(args.workers or min(cfg["workers"], len(comps)), maxtasksperchild=2) as p:
        res = sorted(p.imap_unordered(_task, range(len(comps))), key=lambda r: r["j"])
    print(f"scored in {(time.time() - t0) / 60:.1f} min\n")

    cols = (["name"] + [f"x_{s}" for s in salts] + ["status", "x_b", "x_lo", "solid_lo", "x_hi", "solid_hi", "width_x",
            "dPhi_half", "x_star"] + [f"xstar_{s}" for s in salts] +
            ["dPhi_c_at_xb", "dPhi_a_at_xb", "superheat_star", "kappa_star", "n_mu_failed", "notes"])
    rows = [{"name": nm, **{f"x_{s}": c[i] for i, s in enumerate(salts)}, **r} for r, nm, c in zip(res, names, comps)]
    good = sorted([r for r in rows if r.get("status") == "ok"], key=lambda r: -r["dPhi_half"])
    print(f"  {'bath':10s} {'dPhi*':>6s} {'x*':>6s} {'x_lo':>6s} {'x_hi':>6s} {'width':>6s} {'sh*_K':>5s} {'kappa*':>6s}"
          f"   {'own x_b':>7s} {'dPhi_c':>6s} {'dPhi_a':>6s}   ends (lo / hi)")
    for r in good:
        own = f"{r['x_b']:7.3f} {r['dPhi_c_at_xb']:6.3f} {r['dPhi_a_at_xb']:6.3f}" if np.isfinite(r["dPhi_c_at_xb"]) \
            else f"{r['x_b']:7.3f} {'outside':>13s}"
        sh = f"{r['superheat_star']:5.0f}" if np.isfinite(r["superheat_star"]) else "  >60"
        print(f"  {r['name']:10s} {r['dPhi_half']:6.3f} {r['x_star']:6.3f} {r['x_lo']:6.3f} {r['x_hi']:6.3f} "
              f"{r['width_x']:6.3f} {sh} {r['kappa_star']:6.2f}   {own}   "
              f"{str(r['solid_lo'])[:14]} / {str(r['solid_hi'])[:14]}" + (f"  [{r['notes']}]" if r["notes"] else ""))
    for r in rows:
        if r.get("status") != "ok":
            print(f"  {r['name']:10s} {r['status']}")
    with open(out / "objective_table.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    print(f"\n  dPhi* = half the Phi-window, at the Phi-midpoint x* (best starting AlF3 for this alkali mix); "
          f"i_max = 3F K dPhi*, K not included.\n  sh* = superheat at x* (>60: liquidus below T_op - 60 K). kappa* "
          f"for information (model, not in the score).\n  own x_b: the bath's AlF3 as given, and its margins there."
          f"\n  table -> {out / 'objective_table.csv'}")


if __name__ == "__main__":
    main()