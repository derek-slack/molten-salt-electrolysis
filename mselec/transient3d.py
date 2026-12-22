"""3D current-interrupt transients: the 1D boundary-layer physics on every part of the electrode surface, coupled
through the 3D melt. Fits and predicts the measured voltage traces, the same protocol as fit_elt_dshape --holdout.

Why: the steady 3D model (laplace_conc) only predicts one number per hold. The measurement is V(t) and I(t), so a 3D
model is trusted only if it reproduces the relaxation after each interrupt AND the hold voltage.

Physics (no new terms, nothing fitted that the 1D model does not fit):
  Layers   the 1D lumped model of electrolysis_interrupt (Cell.layer_rhs, Cell.eta): constant D, t_Al fixed,
           x = x_b at the bulk edge, all current carried by Al3+ at the electrode. One layer per surface patch.
  Patches  each electrode's wetted surface is split into front / back / edge faces in --bands height bands, plus the
           bottom (3 x bands + 1 patches per electrode). Layer thickness of patch k: delta_side x f_k, with f_k from
           the natural-convection profile (--flow, same normalisation as laplace_conc, so delta means the same thing).
  Melt     exact for patch-uniform surface potential: the conductance matrix G (A/V) between patches from the 3D
           Laplace solve of laplace_conc (one solve per patch, once per geometry, cached in --network).
  Coupling each electrode is an equipotential. Melt potential just outside patch k:
               anode   Theta_k = phi_a - eta_k        cathode  Theta_k = phi_c + eta_k
           patch currents I = G Theta, sum over anode patches = I(t). Then
               V = phi_a - phi_c = (I(t) - 1_a' G (s eta)) / (1_a' G 1_a),   I_k = V G 1_a + G (s eta)
           so after the interrupt (I = 0) current still flows between patches (front <-> back) while they relax.
  Hold     each pulse starts from the bulk composition and is held at its measured current for its measured hold
           time, then interrupted. The hold time is read from the file, so trim the interrupts with --pre longer
           than the longest hold (trim_interrupts --pre); a hold cut by the window is flagged. Model V_on (end of hold) + V0 is compared with the measured V_on: R_Omega is not
           a parameter here, it comes from kappa and the geometry (plus --R-leads, default 0).

Fitted (shared over trained pulses): D_eff = D_Al (1 - t_Al). Per pulse: delta_c, delta_a (--layers per-pulse, as in
the 1D figures) or shared delta_c, delta_a (--layers shared, stricter); V0 per pulse (solved exactly, it is linear).
Held-out pulses: D_eff fixed; per-pulse mode refits delta_c, delta_a, V0; shared mode refits V0 only.
Only t >= --t-start is fitted (default 3 s, like the 1D figures); earlier data are drawn, not fitted.

Outputs: <out>.csv and <out>_curves.npz (same columns as fit_elt_dshape, so plotting/plot_holdout_traces reads
them), and <out>.png: every relaxation with the fitted / predicted 3D curve, residuals, and the hold voltage.

--check: before fitting, compare the patch model at steady state with the full 3D solve (laplace_conc.solve_I) at the
same delta and D (Nernst-Einstein): cell voltage and front share should agree to about 1 %.

Usage (lengths in cm; the interrupts file from data_prep/trim_interrupts):
  python -m mselec.transient3d RUN_interrupts.csv.gz --name RUN-A --crucible-d 30 --melt-depth 10 --immersion 5 \\
      --h 0.125 --kappa 1.0 --table act.npz --T-C 640 --x-b 0.435 --c-T 3.0e4 --t-al 0.02 --area-rec 30 \\
      --pulses 1-6 --holdout 5-6 --flow-c up --flow-a up --out logs/t3d_RUN-A
  python -m mselec.transient3d --check --check-edges 0.39,0.45 ...same cell options... --out logs/t3d_RUN-A
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pandas as pd

from mselec import electrolysis_interrupt as EI
from mselec import laplace_conc as LC
from mselec._util import parse_pulses

import jax
import jax.numpy as jnp
import diffrax

jax.config.update("jax_enable_x64", True)
F, RG = EI.F, EI.RG


# ------------------------------------------------------------------------------------------------ data
def load_pulse(g, t_start, nbin, t_early):
    """Hold current, hold time and V_on; the relaxation binned (nbin samples) from t_start, and unbinned from
    t_early to t_start (drawn, not fitted)."""
    g = g.sort_values("t_rel")
    t, V, I = (g[c].to_numpy(float) for c in ("t_rel", "V", "I"))
    aI = np.abs(I)
    on = aI > 0.5 * np.median(aI[aI > 1])
    k = np.flatnonzero(on & (t < 0))
    if not len(k):
        return None
    i0 = k[-1]
    while i0 > 0 and on[i0 - 1]:
        i0 -= 1
    win = (t >= -2.0) & (t <= -0.05) & on
    V_on, I_on = float(V[win].mean()), float(np.abs(I[win]).mean())
    post = t > 0
    back = np.flatnonzero(post & on)
    t_stop = (t[back[0]] - 0.1) if len(back) else t.max()
    r = post & (t >= t_start) & (t <= t_stop)
    n = (r.sum() // nbin) * nbin
    tb = t[r][:n].reshape(-1, nbin).mean(1)
    Vb = V[r][:n].reshape(-1, nbin).mean(1)
    tail = V[r][-min(r.sum(), 3000):]
    sig_raw = max(float(np.std(np.diff(tail)) / np.sqrt(2)), 1e-3 / np.sqrt(12))
    e = post & (t >= t_early) & (t < t_start)
    return dict(t=tb, V=Vb, sigma=sig_raw / np.sqrt(nbin), t_e=t[e], V_e=V[e], V_on=V_on, I_on=I_on,
                hold=float(-t[i0]), hold_cut=bool(i0 == 0))


# ------------------------------------------------------------------------------------------------ network
def network(a):
    """Patch conductance matrix G (A/V, full cell), patch areas (m2), electrode, label and layer factor f_k."""
    key = hashlib.sha1(json.dumps({k: getattr(a, k) for k in ("crucible_d", "melt_depth", "immersion", "gap", "width",
                                   "thickness", "h", "kappa", "bands", "flow_a", "flow_c")}).encode()).hexdigest()[:10]
    fn = a.network or f"{a.out}_net.npz"
    if os.path.exists(fn):
        Z = np.load(fn, allow_pickle=True)
        if str(Z["key"]) == key:
            print(f"network: loaded {fn}")
            return {k: Z[k] for k in Z.files}
    t0 = time.time()
    a.box = False
    g = LC.build(a)
    L, n, fc = LC.assemble(g, {"front", "back", "edge", "bottom"})
    h, kap = g["h"], a.kappa * 100.0
    w = LC.weights(g, fc, (a.flow_a, a.flow_c))
    zc = g["z"][fc["iz"]] - (g["Dm"] - g["H"])           # height above the plate bottom
    band = np.minimum((zc / g["H"] * a.bands).astype(int), a.bands - 1)
    lab = np.array([f"{'ac'[e]}:{t}" + ("" if t == "bottom" else f"{b + 1}") for e, t, b in zip(fc["el"], fc["type"], band)])
    names = sorted(set(lab), key=lambda s: (s[0], ["front", "back", "edge", "bottom"].index(s[2:].rstrip("0123456789")),
                                             s))
    pid = np.array([names.index(s) for s in lab])
    P = len(names)
    gh = 2 * kap * h
    d = np.zeros(n)
    np.add.at(d, fc["idx"], gh)
    import scipy.sparse as sp
    A = (L * kap + sp.diags(d)).tocsr()
    try:
        import pyamg
        ml = pyamg.smoothed_aggregation_solver(A, symmetry="symmetric")
        solve = lambda r: ml.solve(r, tol=1e-12, accel="cg", maxiter=500)
    except ImportError:
        import scipy.sparse.linalg as spla
        M = sp.diags(1.0 / A.diagonal())
        solve = lambda r: spla.cg(A, r, M=M, rtol=1e-12, maxiter=60000)[0]
    G = np.zeros((P, P))
    for m in range(P):
        rhs = np.zeros(n)
        np.add.at(rhs, fc["idx"][pid == m], gh)
        p = solve(rhs)
        Ij = gh * ((pid == m) - p[fc["idx"]])               # current from the electrode into the melt, per face cell
        G[:, m] = 2 * np.bincount(pid, weights=Ij, minlength=P)   # x2: mirror half
    asym = np.max(np.abs(G - G.T)) / np.max(np.abs(G))
    G = 0.5 * (G + G.T)
    G -= np.diag(G.sum(1))                                   # rows sum to zero (insulated melt)
    area = 2 * h * h * np.bincount(pid, minlength=P)
    el = np.array([0 if s[0] == "a" else 1 for s in names])
    f = np.empty(P)
    for e in (0, 1):
        sel = fc["el"] == e
        Wbar = np.mean(w[sel])
        for k in np.flatnonzero(el == e):
            f[k] = Wbar / np.mean(w[pid == k])
    an = el == 0
    R_melt = 1.0 / (an @ G @ an)
    print(f"network: {P} patches, {n} melt cells, {len(pid)} face cells, G asymmetry {asym:.1e}, "
          f"R_melt {1e3 * R_melt:.2f} mOhm, active area a/c {1e4 * area[an].sum():.1f}/{1e4 * area[~an].sum():.1f} cm2 "
          f"({time.time() - t0:.0f} s)")
    out = dict(G=G, area=area, el=el, names=np.array(names), f=f, key=key, R_melt=R_melt)
    os.makedirs(os.path.dirname(fn) or ".", exist_ok=True)
    np.savez(fn, **out)
    return out


# ------------------------------------------------------------------------------------------------ model
class Model:
    def __init__(self, net, a):
        xk, gk = LC.load_gamma(a.table, a.T_C, 0)
        self.cell = EI.Cell(EI.JaxThermo(xk, gk), a.n_z)
        self.G = jnp.asarray(net["G"])
        self.an = jnp.asarray(net["el"] == 0, float)
        self.s = jnp.where(self.an > 0, -1.0, 1.0)
        self.area = jnp.asarray(net["area"])
        self.f = jnp.asarray(net["f"])
        self.ga = self.G @ self.an
        self.aga = float(self.an @ self.ga)
        self.P, self.n_z = len(net["el"]), a.n_z
        self.p = dict(T=a.T_C + 273.15, x_b=a.x_b, c_T=a.c_T, t_fixed=a.t_al)
        self.R_leads = a.R_leads * 1e-3
        self.rtol = a.rtol
        self._fwd = jax.jit(jax.vmap(self._one, in_axes=(None, 0, 0, 0, 0, 0)))

    def eta(self, y, p):
        xs, xb = y[:, -1], p["x_b"] * jnp.ones(self.P)
        return jnp.where(self.an > 0, self.cell.eta(xb, xs, p), self.cell.eta(xs, xb, p))

    def volt(self, y, I, p):
        """Cell voltage and patch currents (A, + = electrode into melt) for layer state y at cell current I."""
        se = self.s * self.eta(y, p)
        Gs = self.G @ se
        V = (I - self.an @ Gs) / self.aga
        return V, V * self.ga + Gs

    def _one(self, D_eff, dc, da, I_on, hold, ts):
        p = dict(self.p, D_eff=D_eff)
        dl = (jnp.where(self.an > 0, da, dc) * self.f)[:, None]

        def rhs(t, y, I):
            _, Ik = self.volt(y, I, p)
            return self.cell.layer_rhs(y, -Ik / self.area, dl, p)

        term = diffrax.ODETerm(rhs)
        solver = diffrax.Kvaerno5()
        ctrl = diffrax.PIDController(rtol=self.rtol, atol=self.rtol * 1e-2)
        y0 = self.p["x_b"] * jnp.ones((self.P, self.n_z))
        s1 = diffrax.diffeqsolve(term, solver, 0.0, hold, 1e-4, y0, args=I_on, stepsize_controller=ctrl,
                                 saveat=diffrax.SaveAt(t1=True), max_steps=20000)
        y1 = s1.ys[-1]
        V_on, Ik_on = self.volt(y1, I_on, p)
        s2 = diffrax.diffeqsolve(term, solver, 0.0, ts[-1], 1e-4, y1, args=0.0, stepsize_controller=ctrl,
                                 saveat=diffrax.SaveAt(ts=ts), max_steps=20000)
        V = jax.vmap(lambda y: self.volt(y, 0.0, p)[0])(s2.ys)
        return V, V_on + I_on * self.R_leads, Ik_on

    def run(self, D_eff, dc, da, pulses):
        """pulses: list of data dicts. Returns per pulse (V(t) at t_all, V_on, patch currents at the end of the hold)."""
        T = max(len(p["t_all"]) for p in pulses)
        ts = np.stack([np.r_[p["t_all"], np.full(T - len(p["t_all"]), p["t_all"][-1])] for p in pulses])
        V, Von, Ik = self._fwd(D_eff, jnp.asarray(dc), jnp.asarray(da), jnp.asarray([p["I_on"] for p in pulses]),
                               jnp.asarray([p["hold"] for p in pulses]), jnp.asarray(ts))
        V, Von, Ik = np.asarray(V), np.asarray(Von), np.asarray(Ik)
        return [(V[j, :len(p["t_all"])], float(Von[j]), Ik[j]) for j, p in enumerate(pulses)]


# ------------------------------------------------------------------------------------------------ fit
def fit(model, pulses, shared, D_fixed=None, layers_fixed=None, z0=None, delta0=100e-6):
    """Least squares on t >= t_start. Unknowns (log scale): [D_eff] + layers; V0 per pulse solved exactly."""
    from scipy.optimize import least_squares
    n = len(pulses)
    nL = 2 if shared else 2 * n

    def unpack(z):
        i = 0
        D = D_fixed
        if D is None:
            D, i = 1e-9 * np.exp(z[0]), 1
        if layers_fixed is not None:
            dc, da = np.full(n, layers_fixed[0]), np.full(n, layers_fixed[1])
        elif shared:
            dc, da = np.full(n, 1e-4 * np.exp(z[i])), np.full(n, 1e-4 * np.exp(z[i + 1]))
        else:
            dc, da = 1e-4 * np.exp(z[i:i + n]), 1e-4 * np.exp(z[i + n:i + 2 * n])
        return D, dc, da

    cache = {}

    def solve(z):
        k = z.tobytes()
        if k not in cache:
            cache.clear()
            D, dc, da = unpack(z)
            cache[k] = model.run(D, dc, da, pulses)
        return cache[k]

    def resid(z):
        out = []
        for p, (V, _, _) in zip(pulses, solve(z)):
            m = V[p["fit"]]
            V0 = np.mean(p["V"] - m)
            out.append((m + V0 - p["V"]) / p["sigma"])
        return np.concatenate(out)

    def groups():
        """Columns that touch disjoint pulses share one perturbed solve (all pulses are solved together)."""
        i, out = 0, []
        if D_fixed is None:
            out, i = [[0]], 1
        if layers_fixed is None:
            if shared:
                out += [[i], [i + 1]]
            else:
                out += [list(range(i, i + n)), list(range(i + n, i + 2 * n))]
        return out

    def owner(col):
        """Pulse a column belongs to (None: all pulses)."""
        i = 0 if D_fixed is not None else 1
        if col < i or shared:
            return None
        return (col - i) % n

    sizes = np.array([len(p["fit"]) for p in pulses])
    rows0 = np.r_[0, np.cumsum(sizes)]

    def jac(z, eps=1e-5):
        r0 = resid(z)
        J = np.zeros((r0.size, z.size))
        for cols in groups():
            zp = z.copy()
            zp[cols] += eps
            dr = (resid(zp) - r0) / eps
            for c in cols:
                j = owner(c)
                if j is None:
                    J[:, c] = dr
                else:
                    J[rows0[j]:rows0[j + 1], c] = dr[rows0[j]:rows0[j + 1]]
        return J

    nz = (0 if D_fixed is not None else 1) + (0 if layers_fixed is not None else nL)
    if z0 is None:
        zl = np.full(0 if layers_fixed is not None else nL, np.log(delta0 / 1e-4))
        if D_fixed is None:   # coarse scan of D at the starting layers: the misfit is flat far from the answer
            cand = np.log(np.logspace(-12, -8.5, 8) / 1e-9)
            cost = [np.sum(resid(np.r_[c, zl]) ** 2) for c in cand]
            print("  D scan: " + ", ".join(f"{1e-9 * np.exp(c):.1e}:{v:.3g}" for c, v in zip(cand, cost)), flush=True)
            z0 = np.r_[cand[int(np.argmin(cost))], zl]
        else:
            z0 = zl
    if nz == 0:
        r = resid(z0)
        res = None
    else:
        res = least_squares(resid, z0, jac=jac, method="trf", x_scale=1.0, xtol=1e-8, ftol=1e-10, max_nfev=100,
                            verbose=0)
        z0 = res.x
    D, dc, da = unpack(z0)
    sol = solve(z0)
    rows = []
    for p, (V, Von, Ik), c, an_ in zip(pulses, sol, dc, da):
        m = V[p["fit"]]
        V0 = float(np.mean(p["V"] - m))
        rows.append(dict(V_model=V + V0, V0=V0, V_on_model=Von + V0, delta_c=c, delta_a=an_,
                         rms=float(np.sqrt(np.mean((m + V0 - p["V"]) ** 2))), Ik=Ik))
    return D, rows, z0


# ------------------------------------------------------------------------------------------------ check
def check(net, a, model):
    """Steady patch model (long hold) against the full 3D solve with the same delta and D (Nernst-Einstein)."""
    xk, gk = LC.load_gamma(a.table, a.T_C, 0)
    T_K = a.T_C + 273.15
    kap = a.kappa * 100.0
    D_Al = a.t_al * RG * T_K * kap / (9 * F**2 * a.c_T * a.x_b)
    D_eff = D_Al * (1 - a.t_al)
    dl = a.check_delta_um * 1e-6
    tau = dl**2 / D_eff
    print(f"check: delta {a.check_delta_um:.0f} um, D_Al {D_Al:.3g} m2/s (Nernst-Einstein), tau = delta^2/D_eff "
          f"{tau:.0f} s; hold {30 * tau:.0f} s")
    a.box = False
    g = LC.build(a)
    L, n, fc = LC.assemble(g, {"front", "back", "edge", "bottom"})
    h = g["h"]
    w = LC.weights(g, fc, (a.flow_a, a.flow_c))
    x_lo, x_hi = [float(v) for v in a.check_edges.split(",")]
    sides = (LC.Side(xk, gk, a.x_b, x_hi, a.t_al, T_K), LC.Side(xk, gk, a.x_b, x_lo, a.t_al, T_K))
    ilim = np.empty(len(w))
    for el, sd in ((0, sides[0]), (1, sides[1])):
        sel = fc["el"] == el
        il_mean = 3 * F * a.c_T * D_Al * sd.dPhi / dl
        cap = il_mean * 2 * h * h * sel.sum()
        ilim[sel] = (cap / 2) * w[sel] / np.sum(w[sel] * h * h)
    for I in [float(v) for v in a.check_I.split(",")]:
        s = LC.solve_I(I, L, n, fc, kap, h, ilim, sides)
        sh = lambda el: s["Ij"][(fc["el"] == el) & (fc["type"] == "front")].sum() / s["Ij"][fc["el"] == el].sum()
        pd_ = dict(t_all=np.array([1.0]), I_on=I, hold=30 * tau)
        _, Von, Ik = model.run(D_eff, [dl], [dl], [pd_])[0]
        fr = np.array([str(nm)[2:].startswith("front") for nm in net["names"]])
        psh = lambda el: Ik[fr & (net["el"] == el)].sum() / Ik[net["el"] == el].sum()
        print(f"  I {I:6.2f} A: V full 3D {1e3 * s['V']:8.2f} mV, patch model {1e3 * Von:8.2f} mV "
              f"({100 * (Von / s['V'] - 1):+.2f} %); front share a/c full {100 * sh(0):.1f}/{100 * sh(1):.1f} %, "
              f"patch {100 * psh(0):.1f}/{100 * psh(1):.1f} %")


# ------------------------------------------------------------------------------------------------ plot
def plot(pulses, rows, held, a, D_eff, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID, FIT, PRED = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 8.8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    n = len(pulses)
    fig, ax = plt.subplots(2, n, figsize=(3.1 * n, 6.2), sharex=True, squeeze=False,
                           gridspec_kw=dict(height_ratios=[3, 1.3]))
    for j, (p, r) in enumerate(zip(pulses, rows)):
        hk = p["pulse"] in held
        col = PRED if hk else FIT
        top, bot = ax[0, j], ax[1, j]
        top.plot(p["t_e"], 1e3 * p["V_e"], "o", ms=1.6, color="#b0b0b0", mec="none")
        top.plot(p["t"], 1e3 * p["V"], "o", ms=1.9, color=INK2, alpha=0.55, mec="none")
        top.plot(p["t_all"], 1e3 * r["V_model"], color=col, lw=2.0, ls=(0, (5, 2)) if hk else "-")
        top.axvspan(p["t_all"][0], a.t_start, color="#f3f3f3", lw=0)
        dV = 1e3 * (r["V_on_model"] - p["V_on"])
        top.set_title(f"pulse {p['pulse']}: {p['I_on'] / a.area_rec:.3f} A/cm²\n"
                      f"{'held out: predicted' if hk else 'trained: fitted'}", loc="left", fontsize=9,
                      color=PRED if hk else INK)
        top.text(0.96, 0.96, f"δ_c {1e6 * r['delta_c']:.0f} µm\nδ_a {1e6 * r['delta_a']:.0f} µm\n"
                             f"rms {1e3 * r['rms']:.1f} mV\n\nhold V (mV)\nmeas {1e3 * p['V_on']:.0f}\n"
                             f"model {1e3 * r['V_on_model']:.0f} ({dV:+.0f})",
                 transform=top.transAxes, ha="right", va="top", fontsize=7.8, color=INK, linespacing=1.3,
                 bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID, lw=1))
        e = np.interp(p["t_e"], p["t_all"], r["V_model"])
        bot.plot(p["t_e"], 1e3 * (p["V_e"] - e), color="#b0b0b0", lw=1.0)
        bot.plot(p["t"], 1e3 * (p["V"] - r["V_model"][p["fit"]]), color=col, lw=1.4)
        bot.axhline(0, color=INK2, lw=0.8)
        bot.axvspan(p["t_all"][0], a.t_start, color="#f3f3f3", lw=0)
        bot.set_xlabel("time after interrupt (s)")
        for axx in (top, bot):
            axx.set_xscale("log")
            axx.grid(True, color=GRID, lw=0.5)
            axx.set_axisbelow(True)
    ax[0, 0].set_ylabel("cell voltage after interrupt (mV)")
    ax[1, 0].set_ylabel("data − model (mV)")
    trained = [p["pulse"] for p in pulses if p["pulse"] not in held]
    lay = "δ refitted per pulse" if a.layers == "per-pulse" else "δ shared, held-out pulses: V0 only"
    h = [plt.Line2D([], [], marker="o", ls="none", color=INK2, ms=4, label=f"data (fitted from {a.t_start:g} s)"),
         plt.Line2D([], [], marker="o", ls="none", color="#b0b0b0", ms=4, label="data before that (not fitted)"),
         plt.Line2D([], [], color=FIT, lw=2, label=f"3D fit (trained on pulses {', '.join(map(str, trained))})"),
         plt.Line2D([], [], color=PRED, lw=2, ls=(0, (5, 2)), label=f"3D prediction (D fixed; {lay})")]
    fig.legend(handles=h, loc="upper right", ncol=2, frameon=False, fontsize=8.3, bbox_to_anchor=(0.995, 0.995))
    fig.suptitle(f"{a.name}, {a.T_C:g} °C: 3D cell, {len(rows[0]['Ik'])} surface patches with 1D layers; "
                 f"D_eff {D_eff:.3g} m²/s (shared); hold V from κ = {a.kappa} S/cm and geometry, no ohmic parameter",
                 x=0.01, ha="left", fontsize=10, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out + ".png", dpi=170)
    print(f"wrote {out}.png")


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", help="<RUN>_interrupts.csv.gz (columns pulse, t_rel, V, I)")
    ap.add_argument("--name", default="cell")
    ap.add_argument("--crucible-d", type=float, required=True)
    ap.add_argument("--melt-depth", type=float, required=True)
    ap.add_argument("--immersion", type=float, required=True)
    ap.add_argument("--gap", type=float, default=5.0)
    ap.add_argument("--width", type=float, default=6.0)
    ap.add_argument("--thickness", type=float, default=1.27)
    ap.add_argument("--h", type=float, default=0.25, help="cm, grid spacing of the melt solve")
    ap.add_argument("--kappa", type=float, required=True, help="S/cm")
    ap.add_argument("--table", required=True)
    ap.add_argument("--T-C", type=float, required=True)
    ap.add_argument("--x-b", type=float, required=True)
    ap.add_argument("--c-T", type=float, required=True, help="mol/m3")
    ap.add_argument("--t-al", type=float, required=True, help="t_Al, fixed (the 1D fits' pulse-1 value)")
    ap.add_argument("--area-rec", type=float, required=True, help="cm2, recorded area (labels only)")
    ap.add_argument("--bands", type=int, default=3, help="height bands per face")
    ap.add_argument("--flow-c", choices=["none", "up", "down"], default="up")
    ap.add_argument("--flow-a", choices=["none", "up", "down"], default="up")
    ap.add_argument("--n-z", type=int, default=31)
    ap.add_argument("--pulses", default="1-6")
    ap.add_argument("--holdout", default="")
    ap.add_argument("--layers", choices=["per-pulse", "shared"], default="per-pulse")
    ap.add_argument("--t-start", type=float, default=3.0)
    ap.add_argument("--delta0-um", type=float, default=100.0, help="starting layer thickness")
    ap.add_argument("--t-early", type=float, default=0.04)
    ap.add_argument("--bin", type=int, default=25)
    ap.add_argument("--R-leads", type=float, default=0.0, help="mOhm added to the hold voltage (default none)")
    ap.add_argument("--rtol", type=float, default=1e-8, help="solver tolerance (finite-difference Jacobian needs it tight)")
    ap.add_argument("--network", help="cache file for the patch network (default <out>_net.npz)")
    ap.add_argument("--check", action="store_true", help="steady patch model vs the full 3D solve, then stop")
    ap.add_argument("--check-delta-um", type=float, default=150.0)
    ap.add_argument("--check-edges", help="x_lo,x_hi liquidus edges for --check")
    ap.add_argument("--check-I", default="2,12")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    net = network(a)
    print("patches: " + ", ".join(f"{nm} {1e4 * A:.1f} cm2 f {f:.2f}" for nm, A, f in
                                  zip(net["names"], net["area"], net["f"])))
    model = Model(net, a)
    if a.check:
        if not a.check_edges:
            ap.error("--check needs --check-edges x_lo,x_hi")
        check(net, a, model)
        return
    if not a.file:
        ap.error("give the interrupts file")

    d = pd.read_csv(a.file)
    ks = parse_pulses(a.pulses)
    held = set(parse_pulses(a.holdout)) if a.holdout else set()
    pulses = []
    for k in ks:
        p = load_pulse(d[d.pulse == k], a.t_start, a.bin, a.t_early)
        if p is None:
            print(f"pulse {k}: no hold found, skipped")
            continue
        if p["hold_cut"]:
            print(f"pulse {k}: WARNING the current is on from the start of the window, so the hold time "
                  f"({p['hold']:.0f} s) is cut short; trim the interrupts with --pre longer than the hold")
        p["pulse"] = k
        p["t_all"] = np.r_[p["t_e"], p["t"]]
        p["fit"] = np.arange(len(p["t_e"]), len(p["t_all"]))
        pulses.append(p)
        print(f"pulse {k}: I {p['I_on']:.2f} A ({p['I_on'] / a.area_rec:.3f} A/cm2 recorded), hold {p['hold']:.0f} s, "
              f"V_on {1e3 * p['V_on']:.1f} mV, {len(p['t'])} fitted points"
              + ("  [held out]" if k in held else ""))
    tr = [p for p in pulses if p["pulse"] not in held]
    ho = [p for p in pulses if p["pulse"] in held]
    shared = a.layers == "shared"
    t0 = time.time()
    D, rows_tr, z = fit(model, tr, shared, delta0=a.delta0_um * 1e-6)
    print(f"trained on {[p['pulse'] for p in tr]}: D_eff {D:.4g} m2/s ({time.time() - t0:.0f} s)")
    rows = dict(zip([p["pulse"] for p in tr], rows_tr))
    for p in ho:
        if shared:
            _, r, _ = fit(model, [p], True, D_fixed=D, layers_fixed=(rows_tr[0]["delta_c"], rows_tr[0]["delta_a"]))
        else:
            _, r, _ = fit(model, [p], True, D_fixed=D, delta0=float(np.sqrt(np.mean([r["delta_c"] * r["delta_a"]
                                                                                     for r in rows_tr]))))
        rows[p["pulse"]] = r[0]
    rows = [rows[p["pulse"]] for p in pulses]

    out = []
    C = {}
    print(f"\n  pulse  role       I(A)  delta_c  delta_a  rms(mV)  V_on meas  V_on model  diff")
    for p, r in zip(pulses, rows):
        hk = p["pulse"] in held
        out.append(dict(pulse=p["pulse"], holdout=hk, I_A=p["I_on"], i_A_cm2=p["I_on"] / a.area_rec, hold_s=p["hold"],
                        delta_c_m=r["delta_c"], delta_a_m=r["delta_a"], V0=r["V0"], rms_mV=1e3 * r["rms"],
                        V_on_meas_mV=1e3 * p["V_on"], V_on_model_mV=1e3 * r["V_on_model"], D_eff=D,
                        layers=a.layers))
        C[f"p{p['pulse']}_t"], C[f"p{p['pulse']}_V"] = p["t"], p["V"]
        C[f"p{p['pulse']}_model"] = r["V_model"][p["fit"]]
        C[f"p{p['pulse']}_t_all"], C[f"p{p['pulse']}_model_all"] = p["t_all"], r["V_model"]
        print(f"  {p['pulse']:5d}  {'predicted' if hk else 'fitted   '} {p['I_on']:6.2f}  {1e6 * r['delta_c']:6.0f}   "
              f"{1e6 * r['delta_a']:6.0f}   {1e3 * r['rms']:6.2f}   {1e3 * p['V_on']:8.1f}   {1e3 * r['V_on_model']:8.1f}  "
              f"{100 * (r['V_on_model'] / p['V_on'] - 1):+5.1f} %")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pd.DataFrame(out).to_csv(a.out + ".csv", index=False)
    np.savez(a.out + "_curves.npz", **C)
    print(f"wrote {a.out}.csv, {a.out}_curves.npz")
    plot(pulses, rows, held, a, D, a.out)


if __name__ == "__main__":
    main()
