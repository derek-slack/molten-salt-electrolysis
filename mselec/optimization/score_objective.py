#!/usr/bin/env python3
"""
score_objective.py - re-score a shortlist of baths with the transport-limited current objective (deterministic).

For each bath c0, at T_op and the NOMINAL database (no parameter draws, no structural/regional UQ):
  * W, x_lo   : bo_pool.window (same steps, bisection and driving-force test as the BO)
  * x_hi      : the same walk in the other direction (AlF3 ADDED, other salts' ratios fixed)
  * ln a_AlF3 : mu_Al + 3 mu_F of the liquid, along the same line, from x_lo to x_hi
  * dPhi_c, dPhi_a, kappa, t_Al (prior medians) -> i_max (bath_objective.py); superheat from the liquidus at c0

    $PY saltdb/optimization/score_objective.py --config Data/YAMLs/bo_config_v2.yaml \
        --current "AlF3=50,KF=40,LiF=5,NaF=5" --units wt --top 20 [--proposal FILE] [--bath "B1:KF=...,..." ...]

Shortlist = CURRENT + proposal.csv rows + the --top N pool baths by mean W in bo_runs/<tag>/ensemble.npz
+ any --bath (mole fractions, or --units). Output: printed table + bo_runs/<tag>/objective_table.csv.
Uncertainty is NOT propagated here (t_Al and kappa at prior medians; one parameter set).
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
def edge(ok_at, step, n_bisect, dmax):
    """Walk delta = step, 2 step, ... while ok_at(delta) is True; bisect the first failure.
    Returns (last liquid delta, solid at the edge or None/'liquid to the end'/'failed')."""
    lo, hi, last, d = 0.0, None, None, step
    while d <= dmax + 1e-12:
        ok, top = ok_at(d)
        if ok is None:
            return np.nan, "failed"
        if not ok:
            hi, last = d, top
            break
        lo, d = d, d + step
    if hi is None:
        return dmax, "liquid to the end"
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        ok, top = ok_at(mid)
        if ok is None:
            break
        if ok:
            lo = mid
        else:
            hi, last = mid, top
    return lo, last


def dphi_from_line(x, mu, T_K, x_b):
    """x ascending AlF3 fraction on the line, mu = mu_AlF3 (J/mol); returns dPhi_c, dPhi_a with edges = ends."""
    o = np.argsort(x); x, lna = np.asarray(x)[o], np.asarray(mu)[o] / (ob.R * T_K)
    _, phi = ob.phi_table(x, lna)
    return ob.window_dphi(x, phi, x_b, x[0], x[-1])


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
    m, salts, T, offv = _S["melt"], _S["salts"], _S["T"], _S["offv"]
    bo.SALTS = list(m.salts)
    c0 = _S["comps"][j]
    ia = salts.index("AlF3")
    xb = float(c0[ia])
    r = dict(j=j, x_b=xb)
    try:
        ok0, top0 = bp.liquid_ok(m, bp.path_comp(c0, salts, 0.0), T, offv)
        if not ok0:
            r.update(status="not liquid at T_op" if ok0 is False else "failed", first_solid=top0)
            return r
        # down (AlF3 removed): W and x_lo; up (AlF3 added): delta < 0
        dmax_dn = max(xb - 0.02, 0.0)
        dmax_up = max((0.75 - xb) / 0.25, 0.0)          # up to x_AlF3 = 0.75
        ok_at = lambda d, s: bp.liquid_ok(m, bp.path_comp(c0, salts, s * d), T, offv)
        W, s_lo = edge(lambda d: ok_at(d, +1), _S["step"], _S["bisect"], dmax_dn)
        U, s_hi = edge(lambda d: ok_at(d, -1), _S["step"], _S["bisect"], dmax_up)
        x_lo = bp.path_comp(c0, salts, W)["AlF3"]
        x_hi = bp.path_comp(c0, salts, -U)["AlF3"]
        ds = np.linspace(-U, W, _S["n_line"])
        xs = np.array([bp.path_comp(c0, salts, d)["AlF3"] for d in ds])
        mus = np.array([mu_alf3(m, bp.path_comp(c0, salts, d), T) for d in ds])
        ok = np.isfinite(mus)
        if ok.sum() < 5:
            r.update(status="mu failed", W=W, x_lo=x_lo, x_hi=x_hi)
            return r
        dc, da = dphi_from_line(xs[ok], mus[ok], T, xb)
        lo, hi = T - 60.0, T + 60.0
        tl = m.liquidus(bp.path_comp(c0, salts, 0.0), lo, hi)
        comp = {s: float(v) for s, v in zip(salts, c0)}
        t_med, _ = ob.t_al_prior(xb)
        k_med, _, notes = ob.kappa_prior(comp, T)
        i_med = t_med * ob.R * T * k_med * min(dc, da) / (3 * ob.F * xb * _S["delta"]) / 1e4
        r.update(status="ok", W=W, x_lo=x_lo, solid_lo=s_lo, x_hi=x_hi, solid_hi=s_hi, dPhi_c=dc, dPhi_a=da,
                 limiting="cathode" if dc < da else "anode", kappa=k_med / 100, t_Al=t_med, i_max=i_med,
                 u=(1 - t_med) / t_med, superheat=(T - tl) if np.isfinite(tl) else np.nan,
                 n_mu_failed=int((~ok).sum()), notes="; ".join(notes))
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
    ap.add_argument("--delta", type=float, default=130e-6, help="boundary layer (m); common factor, ranking-neutral")
    ap.add_argument("--n-line", type=int, default=17, help="points along the line for ln a_AlF3")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfg = bp.load_config(args.config)
    salts = list(cfg["salts"])
    out = Path("bo_runs") / cfg["tag"]
    names, comps, Wbo = [], [], []
    if args.current:
        names.append("CURRENT"); comps.append(parse_bath(args.current, salts, args.units)); Wbo.append(np.nan)
    for b in args.bath:
        nm, spec = b.split(":", 1)
        names.append(nm); comps.append(parse_bath(spec, salts, args.units)); Wbo.append(np.nan)
    prop = Path(args.proposal) if args.proposal else out / "proposal.csv"
    if prop.exists():
        for i, r in enumerate(csv.DictReader(open(prop))):
            names.append(f"P{i + 1}"); comps.append(np.array([float(r[s]) for s in salts]))
            Wbo.append(float(r.get("W_mean") or np.nan))
    ens = out / "ensemble.npz"
    if args.top and ens.exists():
        z = np.load(ens, allow_pickle=True)
        if [str(s) for s in z["salts"]] != salts:
            raise SystemExit("ensemble salts differ from the config's")
        W = np.asarray(z["W_adj"], float)
        wp = out / "weights.npy"
        w = np.load(wp) if wp.exists() else np.ones(W.shape[0]); w = w / w.sum()
        mW = np.nansum(W * w[:, None], 0)
        for j in np.argsort(-mW)[:args.top]:
            names.append(f"pool{j}"); comps.append(np.asarray(z["pool"][j], float)); Wbo.append(float(mW[j]))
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
              step=cfg["delta_step"], bisect=cfg["bisect"], n_line=args.n_line, delta=args.delta)
    mp.set_start_method("fork", force=True)
    t0 = time.time()
    with Pool(args.workers or min(cfg["workers"], len(comps)), maxtasksperchild=2) as p:
        res = sorted(p.imap_unordered(_task, range(len(comps))), key=lambda r: r["j"])
    print(f"scored in {(time.time() - t0) / 60:.1f} min\n")

    cols = ["name"] + [f"x_{s}" for s in salts] + ["status", "W_bo_mean", "W", "x_lo", "solid_lo", "x_hi", "solid_hi",
                                                    "dPhi_c", "dPhi_a", "limiting", "kappa", "t_Al", "i_max", "u",
                                                    "superheat", "n_mu_failed", "notes"]
    rows = []
    for r, nm, c, wb in zip(res, names, comps, Wbo):
        rows.append({"name": nm, **{f"x_{s}": c[i] for i, s in enumerate(salts)}, "W_bo_mean": wb, **r})
    good = [r for r in rows if r.get("status") == "ok"]
    rank_W = {id(r): k for k, r in enumerate(sorted(good, key=lambda r: -r["W"]), 1)}
    print(f"  {'bath':10s} {'x_AlF3':>6s} {'W':>6s} {'x_lo':>6s} {'x_hi':>6s} {'dPhi_c':>6s} {'dPhi_a':>6s} {'lim':>4s} "
          f"{'kappa':>5s} {'t_Al':>5s} {'i_max':>6s} {'rankW':>5s} {'sh_K':>5s}  ends (lo / hi)")
    for k, r in enumerate(sorted(good, key=lambda r: -r["i_max"]), 1):
        print(f"  {r['name']:10s} {r['x_b']:6.3f} {r['W']:6.3f} {r['x_lo']:6.3f} {r['x_hi']:6.3f} {r['dPhi_c']:6.3f} "
              f"{r['dPhi_a']:6.3f} {r['limiting'][:4]:>4s} {r['kappa']:5.2f} {r['t_Al']:5.3f} {r['i_max']:6.3f} "
              f"{rank_W[id(r)]:5d} {r['superheat']:5.0f}  {str(r['solid_lo'])[:14]} / {str(r['solid_hi'])[:14]}"
              + (f"  [{r['notes']}]" if r["notes"] else ""))
    for r in rows:
        if r.get("status") != "ok":
            print(f"  {r['name']:10s} {r['status']}" + (f" ({r.get('first_solid')})" if r.get("first_solid") else ""))
    with open(out / "objective_table.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader(); wr.writerows(rows)
    print(f"\n  i_max in A/cm2 at delta {args.delta * 1e6:.0f} um (common factor: use for RANKING); t_Al and kappa at prior"
          f" medians; superheat NaN = liquidus below T_op - 60 K.\n  rankW = rank by the window W among these baths."
          f"\n  table -> {out / 'objective_table.csv'}")


if __name__ == "__main__":
    main()
