"""Salt film on the cathode: boundary layers + a porous solid film that nucleates, grows and dissolves.

Structure after Russell & Newman (J. Electrochem. Soc. 133, 59, 1986, "Formation and growth of a porous salt film";
Part II, LBL-19773), in the pseudo-binary AlF3-R model of electrolysis_interrupt.py.

Without a film (each electrode): one boundary layer, s in [0, 1] (0 = bulk edge, x = x_b; 1 = electrode),
    c_T dx/dt = -(1/delta) dN/ds,   N = -c_T D (1 - t) dPhi/ds / delta + t i / 3F   (toward the electrode),
    N(electrode) = i / 3F   (cathode i > 0, anode -i).
Nucleation: when the cathode surface falls below x_lo - dx_nuc (x_lo = low liquidus edge at T; dx_nuc = the
supersaturation needed; Russell & Newman's critical supersaturation), a film of thickness h0 appears.

With a film (cathode only):
  liquid layer, same equation, translated with the film surface (frame term -(h'/delta) dx/ds), thickness delta;
  porous film, sigma in [0, 1] (0 = film surface, 1 = metal), constant porosity eps, Bruggeman exponent b:
    eps c_T dx/dt = -(1/h) dN_s/dsigma - eps c_T h' (1 - sigma)/h dx/dsigma,
    N_s = -eps^b c_T D (1 - t) dPhi/dsigma / h + t i / 3F,      N_s(metal) = i / 3F   (Al deposits through the pores)
  film surface (one node shared by liquid and pores, half cells on both sides):
    solid formation rate r_s = k_d c_T (x_lo - x_int)   [mol/m2/s; > 0 grows, < 0 dissolves; Part II's recommended
                               kinetics; k_d -> infinity is Part I's saturation condition x_int = x_lo]
    V_int c_T dx_int/dt = N_liquid - N_pores + (x_int - x_s) r_s      (AlF3 balance; the solid takes x_s)
    (1 - eps) rho_s dh/dt = r_s                                      (Part I eq. 59, with the composition jump)
  --deposit surface: Al deposits at the film surface instead (a crust that the metal grows through or over, e.g.
  dendrites); the pores then carry no current and the deposit-site composition is the film surface.
  The film is removed when it dissolves below h0/2. Approximations: no shrinkage flow (liquid and solid molar
  densities differ but the volume change drives no flow), uniform film porosity, no film ohmic drop (i h/kappa eps^b
  is < 1 mV for h < 100 um), anode without film.

Voltage: V = eta(x_b -> x_anode surface) + eta(x_metal -> x_b) + V_f + offset, with x_metal the liquid at the cathode
metal (in the pores when there is a film), eta = (RT/3F)(1 - t) int Phi'/x dx, and V_f the fast term of the fit as an
RC element, dV_f/dt = (R_f i - V_f)/tau_f. The offset is profiled per pulse and window (it absorbs V0, and I R_Omega
on the holds).

The run is continuous through the measured current: it starts at the interrupt of --start-pulse (steady layers at
that current, no film) and follows every hold and rest to the end of the last pulse, so a film left from one pulse
carries into the next. Transport (D_Al, delta_c, delta_a, R_f, tau_f) comes from a pulse 1-5 fit (--fit); the film
parameters dx_nuc, eps, k_d are set (--dx-nuc, --eps, --kd) or fitted to the rests (--fit-film). x_s and rho_s are
the solid at the low edge (default an M3AlF6-type: x_s = 0.25, rho_s ~ 4 x 1.24e4 mol/m3 on the per-equivalent basis
of R; replace with the database phase).

Outputs: <out>_summary.csv (per pulse: nucleation time, film thickness at the interrupt, film end in the rest, the
measured spike, offsets, rms), <out>_curves.npz, <out>.png (holds, rests, h(t)).

Usage (from the repository root; seconds to minutes per run, CPU):
  JAX_PLATFORMS=cpu $JPY saltdb/electrochem/salt_film.py runs/RUN-A/RUN_A_full_interrupts.csv.gz \
      --fit "${STEM}_dshape_n0_asym_fast_diag.csv" --table logs/act_table.npz --T-C 655 \
      --x-b 0.44 --c-T 3.0e4 --area 30e-4 --pulses 6-9 --dx-nuc 0.02 --eps 0.3 --kd 1e-5 \
      --out runs/RUN-A/RUN_A_film
"""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import diffrax  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import electrolysis_interrupt as E  # noqa: E402

F, RG = 96485.33212, 8.314462618
GL_X, GL_W = (jnp.asarray(a) for a in np.polynomial.legendre.leggauss(24))
H_SCALE = 1e-6  # film thickness state in um
# fixed relative save grid for every segment: fine near the segment start (an interrupt or a switch), even later
U_SAVE = np.unique(np.concatenate([np.geomspace(1e-7, 1.0, 500), np.linspace(2e-3, 1.0, 400)]))


def parse_pulses(spec):
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


# ----------------------------------------------------------------------------------------------------- the model
class FilmCell:
    def __init__(self, thermo, n_l, n_f, T_C, x_lo):
        self.th, self.nl, self.nf = thermo, n_l, n_f
        self.ds, self.dsig = 1.0 / (n_l - 1), 1.0 / (n_f - 1)
        self.sig = jnp.linspace(0.0, 1.0, n_f)
        self.T, self.x_lo = T_C + 273.15, x_lo
        self._solve = {m: jax.jit(lambda y0, t0, t1, i, p, m=m: self._integrate(m, y0, t0, t1, i, p))
                       for m in ("liquid", "film")}

    # -- pieces
    def eta(self, x_from, x_to, p):
        half, mid = 0.5 * (x_to - x_from), 0.5 * (x_to + x_from)
        xq = mid[..., None] + half[..., None] * GL_X
        f = (1 - p["t_al"]) * self.th.dphi(xq) / xq
        return RG * self.T / (3 * F) * half * jnp.sum(GL_W * f, axis=-1)

    def phi(self, x):
        """Phi with x held inside the table (a pore liquid driven past the table edge stops responding there; the run
        reports it, see x_metal_min in the summary)."""
        return self.th.phi(jnp.clip(x, self.th.lo + 1e-4, self.th.hi - 1e-4))

    def _layer(self, x, iz, delta, p, hdot=0.0, open_end=False):
        """Liquid layer: dx/dt on its nodes (node 0 Dirichlet). open_end: the last node is the film surface, so only
        the interior is returned along with the flux on the last face."""
        phi = self.phi(x)
        Nf = -p["c_T"] * p["D"] * (1 - p["t_al"]) * (phi[1:] - phi[:-1]) / (delta * self.ds) + p["t_al"] * iz / (3 * F)
        div_int = (Nf[1:] - Nf[:-1]) / self.ds
        dx_int = -div_int / (p["c_T"] * delta)
        if open_end:
            adv = -(hdot / delta) * (x[2:] - x[:-2]) / (2 * self.ds)
            return jnp.concatenate([jnp.zeros(1), dx_int + adv]), Nf[-1]
        div_el = (iz / (3 * F) - Nf[-1]) / (0.5 * self.ds)
        return jnp.concatenate([jnp.zeros(1), dx_int, jnp.atleast_1d(-div_el / (p["c_T"] * delta))])

    def unpack(self, mode, y):
        nl, nf = self.nl, self.nf
        if mode == "liquid":
            return dict(xc=y[:nl], xa=y[nl:2 * nl], Vf=y[2 * nl])
        return dict(xl=y[:nl], xf=y[nl:nl + nf - 1], xa=y[nl + nf - 1:2 * nl + nf - 1], Vf=y[2 * nl + nf - 1],
                    h=H_SCALE * y[2 * nl + nf])

    def rhs(self, mode, t, y, args):
        i, p = args
        s = self.unpack(mode, y)
        dxa = self._layer(s["xa"], -i, p["delta_a"], p)
        dVf = (p["R_f"] * i - s["Vf"]) / p["tau_f"]
        if mode == "liquid":
            return jnp.concatenate([self._layer(s["xc"], i, p["delta_c"], p), dxa, jnp.atleast_1d(dVf)])
        h, x_int = s["h"], s["xl"][-1]
        ip = p["f_metal"] * i  # current that deposits Al at the metal, through the pores; the rest at the film surface
        r_s = p["kd"] * p["c_T"] * (self.x_lo - x_int)
        hc = p["h0"] / 3
        r_s = jnp.where(r_s < 0, r_s * h**2 / (h**2 + hc**2), r_s)  # dissolution slows as the film vanishes
        hdot = r_s / ((1 - p["eps"]) * p["rho_s"])
        dxl_in, N_liq = self._layer(s["xl"], i, p["delta_c"], p, hdot=hdot, open_end=True)
        xfull = jnp.concatenate([jnp.atleast_1d(x_int), s["xf"]])
        phif = self.phi(xfull)
        Ns = (-p["eps"] ** p["brug"] * p["c_T"] * p["D"] * (1 - p["t_al"]) * (phif[1:] - phif[:-1]) / (h * self.dsig)
              + p["t_al"] * ip / (3 * F))
        epsc = p["eps"] * p["c_T"]
        V_int = p["c_T"] * p["delta_c"] * self.ds / 2 + epsc * h * self.dsig / 2
        dx_int = (N_liq - Ns[0] - (i - ip) / (3 * F) + (x_int - p["x_s"]) * r_s) / V_int
        dxf_in = (-(Ns[1:] - Ns[:-1]) / (epsc * h * self.dsig)
                  - hdot * (1 - self.sig[1:-1]) / h * (xfull[2:] - xfull[:-2]) / (2 * self.dsig))
        dxf_m = (Ns[-1] - ip / (3 * F)) / (epsc * h * self.dsig / 2)
        return jnp.concatenate([dxl_in, jnp.atleast_1d(dx_int), dxf_in, jnp.atleast_1d(dxf_m), dxa,
                                jnp.atleast_1d(dVf), jnp.atleast_1d(hdot / H_SCALE)])

    def voltage(self, mode, ys, p):
        nl, nf = self.nl, self.nf
        xa_s = ys[:, 2 * nl - 1] if mode == "liquid" else ys[:, 2 * nl + nf - 2]
        if mode == "liquid":
            xm = ys[:, nl - 1]
        else:  # composition where Al deposits: the metal (in the pores) or the film surface
            xm = jnp.where(p["f_metal"] > 0.5, ys[:, nl + nf - 2], ys[:, nl - 1])
        Vf = ys[:, 2 * nl] if mode == "liquid" else ys[:, 2 * nl + nf - 1]
        xb = p["x_b"] * jnp.ones_like(xm)
        cl = lambda v: jnp.clip(v, self.th.lo + 1e-4, self.th.hi - 1e-4)  # noqa: E731
        return self.eta(xb, cl(xa_s), p) + self.eta(cl(xm), xb, p) + Vf, xm, xa_s

    def _integrate(self, mode, y0, t0, t1, i, p):
        ts = t0 + (t1 - t0) * jnp.asarray(U_SAVE)
        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(lambda t, y, a: self.rhs(mode, t, y, a)), diffrax.Kvaerno5(), t0, t1, 1e-6, y0,
            args=(i, p), saveat=diffrax.SaveAt(ts=ts),
            stepsize_controller=diffrax.PIDController(rtol=p["rtol"], atol=p["atol"]),
            max_steps=400_000, throw=False)
        V, xm, xa = self.voltage(mode, sol.ys, p)
        return ts, sol.ys, V, xm, sol.result == diffrax.RESULTS.successful

    # -- state changes
    def steady(self, i, p):
        """Steady layers at current density i, no film (Phi linear across each layer)."""
        s = jnp.linspace(0.0, 1.0, self.nl)
        pb = self.th.phi(p["x_b"])
        xc = self.th.phi_inv(pb - i * s * p["delta_c"] / (3 * F * p["c_T"] * p["D"]), p["x_b"])
        xa = self.th.phi_inv(pb + i * s * p["delta_a"] / (3 * F * p["c_T"] * p["D"]), p["x_b"])
        return np.concatenate([np.asarray(xc), np.asarray(xa), [p["R_f"] * i]])

    def nucleate(self, y, p):
        s = self.unpack("liquid", y)
        xs = float(s["xc"][-1])
        return np.concatenate([np.asarray(s["xc"]), np.full(self.nf - 1, xs), np.asarray(s["xa"]), [float(s["Vf"])],
                               [p["h0"] / H_SCALE]])

    def remove_film(self, y):
        s = self.unpack("film", y)
        return np.concatenate([np.asarray(s["xl"]), np.asarray(s["xa"]), [float(s["Vf"])]])


# --------------------------------------------------------------------------------------------------- simulation
def simulate(cell, segments, y0, p, log=None, t_ref=0.0):
    """segments: [(t_a, t_b, i)], contiguous. Returns dict of arrays over time, plus switch events."""
    mode, y = "liquid", np.asarray(y0, float)
    out = {k: [] for k in ("t", "V", "x_metal", "h", "mode")}
    events = []
    jp = {k: jnp.asarray(v) for k, v in p.items()}

    def switch_index(mode, ys, xm):
        if mode == "liquid":
            bad = np.where(xm < cell.x_lo - p["dx_nuc"])[0]
        else:
            bad = np.where(H_SCALE * ys[:, -1] < 0.5 * p["h0"])[0]
        bad = bad[bad > 0]
        return int(bad[0]) if len(bad) else None

    def store(mode, ts, ys, V, xm, upto):
        out["t"].append(ts[:upto]), out["V"].append(V[:upto]), out["x_metal"].append(xm[:upto])
        out["h"].append(H_SCALE * ys[:upto, -1] if mode == "film" else np.zeros(upto))
        out["mode"].append(np.full(upto, mode == "film"))

    for (ta, tb, i) in segments:
        t, n_sw = ta, 0
        while t < tb - 1e-9:
            ts, ys, V, xm, ok = (np.asarray(a) for a in cell._solve[mode](jnp.asarray(y), t, tb, i, jp))
            if not bool(ok):
                raise RuntimeError(f"solver failed in {mode} mode, t {t:.1f}-{tb:.1f} s, i {i:.0f} A/m2")
            j = switch_index(mode, ys, xm)
            if j is None:
                store(mode, ts, ys, V, xm, len(ts))
                y, t = ys[-1], tb
                continue
            # refine the switch between saved points j-1 and j
            store(mode, ts, ys, V, xm, j)
            ts2, ys2, V2, xm2, ok2 = (np.asarray(a) for a in cell._solve[mode](jnp.asarray(ys[j - 1]), ts[j - 1],
                                                                                 ts[j], i, jp))
            if not bool(ok2):
                raise RuntimeError(f"solver failed refining a switch in {mode} mode near t {ts[j]:.1f} s")
            k = switch_index(mode, ys2, xm2)
            k = len(ts2) - 1 if k is None else k
            store(mode, ts2, ys2, V2, xm2, k + 1)
            t_sw, y_sw = float(ts2[k]), ys2[k]
            events.append((t_sw, "nucleation" if mode == "liquid" else "film gone"))
            if log:
                log(f"  t {t_sw - t_ref:9.1f} s: {events[-1][1]} (i {i / 1e4:.3f} A/cm2)")
            y = cell.nucleate(y_sw, p) if mode == "liquid" else cell.remove_film(y_sw)
            mode = "film" if mode == "liquid" else "liquid"
            t, n_sw = t_sw, n_sw + 1
            if n_sw > 50:
                raise RuntimeError("more than 50 film switches in one segment (chattering): check dx_nuc / h0")
    res = {k: np.concatenate(v) for k, v in out.items()}
    o = np.argsort(res["t"], kind="stable")
    return {k: v[o] for k, v in res.items()}, events


# --------------------------------------------------------------------------------------------------------- data
def load_trace(path):
    d = pd.read_csv(path)
    d["t_abs"] = d["t_star"] + d["t_rel"]
    full = d.sort_values("t_abs").drop_duplicates(subset="t_abs").reset_index(drop=True)
    stars = d.groupby("pulse")["t_star"].first()
    return full, stars


def current_segments(full, t0, t1, area, thresh=0.5):
    w = full[(full.t_abs >= t0) & (full.t_abs <= t1)]
    on = (w.I.abs() > thresh).values
    t = w.t_abs.values
    segs, start = [], 0
    for k in range(1, len(on) + 1):
        if k == len(on) or on[k] != on[start]:
            ta, tb = (t0 if start == 0 else 0.5 * (t[start - 1] + t[start])), (t1 if k == len(on) else
                                                                              0.5 * (t[k - 1] + t[k]))
            I = abs(float(np.median(w.I.values[start:k]))) if on[start] else 0.0  # cathodic current density > 0
            if tb - ta > 0.5 or not segs:
                segs.append([ta, tb, I / area])
            else:  # a blip: merge into the previous segment
                segs[-1][1] = tb
            start = k
    merged = [segs[0]]
    for s in segs[1:]:
        if abs(s[2] - merged[-1][2]) < 1e-6 * max(1.0, abs(s[2])):
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [tuple(s) for s in merged]


def pulse_windows(full, stars, k, area, segs):
    ts = float(stars[k])
    hold = [s for s in segs if s[0] < ts - 0.05 <= s[1]]
    t_hold0 = hold[0][0] if hold else ts - 600
    nxt = [s for s in segs if s[0] >= ts and s[2] != 0.0]
    t_rest1 = nxt[0][0] if nxt else float(full.t_abs.max())
    g = full[(full.t_abs > ts + 0.03) & (full.t_abs < t_rest1 - 0.1)]
    gh = full[(full.t_abs > t_hold0 + 1.0) & (full.t_abs < ts - 0.1)]
    return dict(t_star=ts, i=hold[0][2] if hold else np.nan, t_hold0=t_hold0, t_rest1=t_rest1,
                rest=(g.t_abs.values - ts, g.V.values), hold=(gh.t_abs.values - ts, gh.V.values))


def log_bins(t, V, per_decade=20, t_min=0.03):
    m = t > t_min
    t, V = t[m], V[m]
    e = 10 ** np.arange(np.log10(t.min()), np.log10(t.max()) + 1e-9, 1 / per_decade)
    idx = np.digitize(t, e)
    keep = [j for j in np.unique(idx) if (idx == j).sum()]
    return (np.array([np.exp(np.log(t[idx == j]).mean()) for j in keep]),
            np.array([V[idx == j].mean() for j in keep]))


def spike_time(t, V, rest):
    tb, Vb = log_bins(t, V, 12)
    rate = -np.gradient(Vb, np.log(tb))
    m = (tb > 30) & (tb < 0.97 * rest)
    sel = (tb > 10) & (tb < 30)
    if m.sum() < 3 or not sel.any():
        return np.nan
    base = np.median(rate[sel])
    j = int(np.argmax(rate[m]))
    return float(tb[m][j]) if rate[m][j] > 1.3 * base else np.nan


# --------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="interrupts CSV with the full holds and rests (pulse, status, t_star, t_rel, V, I)")
    ap.add_argument("--fit", required=True, help="pulse 1-5 fit CSV (fit_elt_dshape.py, constant D, fast term)")
    ap.add_argument("--table", required=True, help="activity table with Gamma > 0 throughout (a cropped table)")
    ap.add_argument("--T-C", type=float, required=True)
    ap.add_argument("--x-b", type=float, required=True)
    ap.add_argument("--c-T", type=float, required=True)
    ap.add_argument("--area", type=float, required=True, help="m2")
    ap.add_argument("--t-al", type=float, default=0.02)
    ap.add_argument("--pulses", default="6-9")
    ap.add_argument("--start-pulse", type=int, help="start at this pulse's interrupt (default: first pulse - 1)")
    ap.add_argument("--dx-nuc", type=float, default=0.02, help="supersaturation for nucleation (x below x_lo)")
    ap.add_argument("--eps", type=float, default=0.3, help="film porosity")
    ap.add_argument("--kd", type=float, default=1e-5, help="growth/dissolution rate constant (m/s); large = saturation")
    ap.add_argument("--deposit", choices=["metal", "surface"], default="metal",
                    help="where Al deposits once a film exists: at the metal through the pores (Russell-Newman), or "
                         "at the film surface (metal grown through/over the crust, e.g. dendrites)")
    ap.add_argument("--brug", type=float, default=1.5, help="Bruggeman exponent for pore transport")
    ap.add_argument("--x-solid", type=float, default=0.25, help="x(AlF3) of the solid (M3AlF6: 0.25)")
    ap.add_argument("--rho-solid", type=float, default=4.9e4, help="solid molar density, mol/m3, basis of c_T")
    ap.add_argument("--h0", type=float, default=1e-7, help="film thickness at nucleation (m)")
    ap.add_argument("--n-liq", type=int, default=81)
    ap.add_argument("--n-film", type=int, default=21)
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--atol", type=float, default=1e-9)
    ap.add_argument("--fit-film", help="comma list of parameters to fit to the rests: dx_nuc, eps, kd, and delta_c "
                                       "(cathode layer above i_lim, if transport differs from pulses 1-5)")
    ap.add_argument("--sigma", type=float, default=1e-3, help="V, per binned rest point (fit)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    pulses = parse_pulses(a.pulses)
    P = pd.read_csv(a.fit)
    if "holdout" in P:
        P = P[P["holdout"] != True]  # noqa: E712
    D = float(P["D_Al0"].iloc[0])
    dc = float(P["delta_c_eff_m"].mean() if "delta_c_eff_m" in P else P["delta_c_m"].mean())
    da = float(P["delta_a_eff_m"].mean() if "delta_a_eff_m" in P else P["delta_a_m"].mean())
    R_f = float(P["R_f_V_per_Acm2"].iloc[0]) / 1e4 if "R_f_V_per_Acm2" in P and np.isfinite(
        P["R_f_V_per_Acm2"].iloc[0]) else 0.0  # V per A/m2
    tau_f = float(P["tau_f"].iloc[0]) if "tau_f" in P and np.isfinite(P["tau_f"].iloc[0]) else 1.0
    x, g = E.load_gamma(a.table, a.T_C, 0)
    Z = np.load(a.table, allow_pickle=True)
    edges = {str(s): float(xe) for tc, s, xe in zip(Z["edge_T_C"], Z["edge_side"], Z["edge_x"])
             if abs(float(tc) - a.T_C) < 1e-6}
    x_lo = edges["low"]
    cell = FilmCell(E.JaxThermo(x, g), a.n_liq, a.n_film, a.T_C, x_lo)
    p = dict(D=D, delta_c=dc, delta_a=da, R_f=R_f, tau_f=tau_f, c_T=a.c_T, t_al=a.t_al, x_b=a.x_b,
             dx_nuc=a.dx_nuc, eps=a.eps, kd=a.kd, brug=a.brug, f_metal=1.0 if a.deposit == "metal" else 0.0,
             x_s=a.x_solid, rho_s=a.rho_solid, h0=a.h0,
             rtol=a.rtol, atol=a.atol)
    print(f"transport from {os.path.basename(a.fit)}: D_Al {D:.3g} m2/s, delta_c {1e6 * dc:.0f} um, delta_a "
          f"{1e6 * da:.0f} um, R_f {1e3 * R_f * 1e4:.0f} mV per A/cm2, tau_f {tau_f:.2g} s; x_lo {x_lo:.4f} at "
          f"{a.T_C:g} C; i_lim (liquidus) {3 * F * a.c_T * D / dc * float(cell.th.phi(a.x_b) - cell.th.phi(x_lo)) / 1e4:.3f} "
          f"A/cm2")

    full, stars = load_trace(a.file)
    k0 = a.start_pulse if a.start_pulse is not None else pulses[0] - 1
    t0 = float(stars[k0])
    nxt = [k for k in stars.index if k > pulses[-1]]
    t1 = float(stars[nxt[0]]) - 1.0 if nxt else float(full.t_abs.max())
    segs = current_segments(full, t0 - 5.0, t1, a.area)
    segs_all = current_segments(full, t0 - 5.0, float(full.t_abs.max()), a.area)  # for the pulse windows
    i_start = [s for s in segs if s[0] <= t0 - 0.5 <= s[1]][0][2]
    segs = [(max(s[0], t0), s[1], s[2]) for s in segs if s[1] > t0]
    segs[0] = (t0, segs[0][1], 0.0) if segs[0][2] != 0.0 and segs[0][1] - t0 < 1.0 else segs[0]
    ts_last = float(stars[pulses[-1]])  # stop at the end of the last pulse's rest (the next hold's start)
    nxt_on = [s for s in segs if s[0] >= ts_last and s[2] != 0.0]
    if nxt_on:
        segs = [s for s in segs if s[0] < nxt_on[0][0]]
    segs = [s for s in segs if s[1] - s[0] > 1e-6]
    print(f"current schedule from pulse {k0}'s interrupt ({len(segs)} segments, {(t1 - t0) / 60:.0f} min):")
    for s in segs:
        print(f"  {s[0] - t0:8.1f} - {s[1] - t0:8.1f} s   i {s[2] / 1e4:.3f} A/cm2")
    t_sim_end = segs[-1][1]
    W = {k: pulse_windows(full, stars, k, a.area, segs_all) for k in pulses}
    for k in pulses:  # a rest is compared only as far as the simulation runs
        w = W[k]
        if w["t_rest1"] > t_sim_end:
            w["t_rest1"] = t_sim_end
            tr_, Vr = w["rest"]
            m = w["t_star"] + tr_ < t_sim_end - 0.1
            w["rest"] = (tr_[m], Vr[m])

    def run(pp, verbose=False):
        y0 = cell.steady(i_start, pp)
        return simulate(cell, segs, y0, pp, log=print if verbose else None, t_ref=t0)

    def rest_resid(res):
        r_all, info = [], {}
        for k in pulses:
            w = W[k]
            tb, Vb = log_bins(*w["rest"])
            Vm = np.interp(w["t_star"] + tb, res["t"], res["V"])
            off = float(np.mean(Vb - Vm))
            r_all.append((Vb - Vm - off) / a.sigma)
            info[k] = dict(off_rest=off, rms_rest_mV=1e3 * float(np.sqrt(np.mean((Vb - Vm - off) ** 2))))
        return np.concatenate(r_all), info

    if a.fit_film:
        names = [n.strip() for n in a.fit_film.split(",")]
        to_z = {"dx_nuc": lambda v: v / 0.01, "eps": lambda v: np.log(v / (1 - v)), "kd": lambda v: np.log10(v),
                "delta_c": lambda v: np.log(v / 1e-4)}
        from_z = {"dx_nuc": lambda z: 0.01 * z, "eps": lambda z: 1 / (1 + np.exp(-z)), "kd": lambda z: 10.0 ** z,
                  "delta_c": lambda z: 1e-4 * np.exp(z)}
        lo = {"dx_nuc": 0.0, "eps": -4.0, "kd": -9.0, "delta_c": np.log(0.2)}
        hi = {"dx_nuc": 8.0, "eps": 3.0, "kd": -1.0, "delta_c": np.log(5.0)}
        from scipy.optimize import least_squares

        def resid(z):
            pp = dict(p, **{n: from_z[n](z[j]) for j, n in enumerate(names)})
            try:
                r, _ = rest_resid(run(pp)[0])
            except RuntimeError as e:
                print(f"  ({e}) -> penalty")
                r = np.full(sum(len(log_bins(*W[k]["rest"])[0]) for k in pulses), 1e3)
            print("  " + ", ".join(f"{n} {from_z[n](z[j]):.4g}" for j, n in enumerate(names))
                  + f"  -> rms {a.sigma * 1e3 * np.sqrt(np.mean(r ** 2)):.2f} mV", flush=True)
            return r

        t_f = time.time()
        z0 = np.array([np.clip(to_z[n](p[n]), lo[n] + 1e-6, hi[n] - 1e-6) for n in names])
        rf = least_squares(resid, z0, bounds=([lo[n] for n in names], [hi[n] for n in names]), diff_step=1e-2,
                           x_scale="jac", verbose=1)
        p.update({n: from_z[n](rf.x[j]) for j, n in enumerate(names)})
        print(f"fitted in {(time.time() - t_f) / 60:.1f} min: " + ", ".join(f"{n} {p[n]:.4g}" for n in names))
        if "delta_c" in names:
            il = 3 * F * a.c_T * p["D"] / p["delta_c"] * float(cell.th.phi(a.x_b) - cell.th.phi(x_lo)) / 1e4
            print(f"  delta_c {1e6 * p['delta_c']:.0f} um (pulse 1-5 fit: {1e6 * dc:.0f} um) -> K_c x{dc / p['delta_c']:.2f}, "
                  f"i_lim (liquidus) {il:.3f} A/cm2")

    t_r = time.time()
    res, events = run(p, verbose=True)
    print(f"forward run {time.time() - t_r:.1f} s; film: dx_nuc {p['dx_nuc']:.4g}, eps {p['eps']:.3g}, "
          f"k_d {p['kd']:.3g} m/s, x_s {p['x_s']}, rho_s {p['rho_s']:.3g}")
    r, info = rest_resid(res)

    rows = []
    for k in pulses:
        w = W[k]
        ts = w["t_star"]
        nuc = [e[0] - ts for e in events if e[1] == "nucleation" and w["t_hold0"] - 1 <= e[0] <= ts]
        gone = [e[0] - ts for e in events if e[1] == "film gone" and ts <= e[0] <= w["t_rest1"]]
        h_star = float(np.interp(ts, res["t"], res["h"]))
        th_, Vh = w["hold"]
        Vmh = np.interp(ts + th_, res["t"], res["V"])
        off_h = float(np.mean(Vh - Vmh)) if len(th_) else np.nan
        rms_h = 1e3 * float(np.sqrt(np.mean((Vh - Vmh - off_h) ** 2))) if len(th_) else np.nan
        rows.append(dict(pulse=k, i_A_cm2=w["i"] / 1e4, hold_s=ts - w["t_hold0"], rest_s=w["t_rest1"] - ts,
                         nucleation_s_before_interrupt=-nuc[0] if nuc else np.nan, h_at_interrupt_um=1e6 * h_star,
                         film_gone_s_after_interrupt=gone[0] if gone else np.nan,
                         measured_spike_s=spike_time(*w["rest"], w["t_rest1"] - ts),
                         offset_rest_mV=1e3 * info[k]["off_rest"], rms_rest_mV=info[k]["rms_rest_mV"],
                         offset_hold_mV=1e3 * off_h, rms_hold_mV=rms_h,
                         x_metal_min=float(np.min(res["x_metal"][(res["t"] >= w["t_hold0"]) & (res["t"] <= ts)]))))
    S = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\n" + S.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if S["x_metal_min"].min() < float(cell.th.lo) + 2e-4:
        print(f"WARNING: the deposit-site liquid reached the table edge x = {float(cell.th.lo):.3f}: the pores are "
              "starved (film too dense / too thick for the current); try a larger eps or --deposit surface")
    print(f"\nrests: rms {a.sigma * 1e3 * np.sqrt(np.mean(r ** 2)):.2f} mV over pulses {pulses}")
    S.assign(**{k: v for k, v in dict(dx_nuc=p["dx_nuc"], eps=p["eps"], kd=p["kd"], x_s=p["x_s"], rho_s=p["rho_s"],
                                         brug=p["brug"], h0=p["h0"]).items()}).to_csv(a.out + "_summary.csv",
                                                                                     index=False, float_format="%.6g")
    np.savez(a.out + "_curves.npz", **{k: v for k, v in res.items()}, events_t=np.array([e[0] for e in events]),
             events_kind=np.array([e[1] for e in events]), **{f"p{k}_t_star": W[k]["t_star"] for k in pulses})

    # ------------------------------------------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    MODEL, FILM, OBS = "#257de0", "#f47230", "#00b894"
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    n = len(pulses)
    fig, ax = plt.subplots(3, n, figsize=(3.6 * n, 8.4), squeeze=False)
    for j, k in enumerate(pulses):
        w, row = W[k], rows[j]
        ts = w["t_star"]
        th_, Vh = w["hold"]
        ax[0, j].plot(th_, 1e3 * Vh, ".", ms=1.5, color=INK2, alpha=0.4)
        mh = (res["t"] >= w["t_hold0"]) & (res["t"] <= ts)
        ax[0, j].plot(res["t"][mh] - ts, 1e3 * (res["V"][mh] + row["offset_hold_mV"] / 1e3), color=MODEL, lw=1.6)
        ax[0, j].set_title(f"pulse {k}: {w['i'] / 1e4:.3f} A/cm²\nhold (model + offset {row['offset_hold_mV']:.0f} mV)",
                           loc="left", fontsize=9, color=INK)
        tr_, Vr = w["rest"]
        ax[1, j].plot(tr_, 1e3 * Vr, ".", ms=1.5, color=INK2, alpha=0.4)
        mr = (res["t"] > ts + 1e-3) & (res["t"] <= w["t_rest1"])
        ax[1, j].plot(res["t"][mr] - ts, 1e3 * (res["V"][mr] + info[k]["off_rest"]), color=MODEL, lw=1.6)
        ax[1, j].set_xscale("log")
        ax[1, j].set_title(f"rest: rms {row['rms_rest_mV']:.1f} mV", loc="left", fontsize=9, color=INK)
        m = (res["t"] >= w["t_hold0"]) & (res["t"] <= w["t_rest1"])
        ax[2, j].plot(res["t"][m] - ts, 1e6 * res["h"][m], color=FILM, lw=1.6)
        ax[2, j].axvline(0, color=INK2, lw=0.8)
        for axx, xv, c, lab in ((ax[1, j], row["measured_spike_s"], OBS, "measured spike"),
                                (ax[1, j], row["film_gone_s_after_interrupt"], FILM, "model: film gone"),
                                (ax[2, j], row["measured_spike_s"], OBS, None),
                                (ax[2, j], row["film_gone_s_after_interrupt"], FILM, None)):
            if np.isfinite(xv):
                axx.axvline(xv, color=c, lw=1.2, ls=(0, (4, 2)), label=lab)
        ax[2, j].set_title(f"film: {row['h_at_interrupt_um']:.1f} µm at the interrupt", loc="left", fontsize=9,
                           color=INK)
        ax[0, j].set_xlabel("time before interrupt (s)")
        ax[1, j].set_xlabel("time after interrupt (s)")
        ax[2, j].set_xlabel("time from interrupt (s)")
        for axx in ax[:, j]:
            axx.grid(True, color=GRID, lw=0.5)
            axx.set_axisbelow(True)
    ax[0, 0].set_ylabel("cell voltage, hold (mV)")
    ax[1, 0].set_ylabel("cell voltage, rest (mV)")
    ax[2, 0].set_ylabel("film thickness h (µm)")
    ax[1, 0].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.suptitle(f"RUN-A, {a.T_C:g} °C: salt-film model (transport from pulses 1-5; film: Δx_nuc "
                 f"{p['dx_nuc']:.3g}, ε {p['eps']:.2g}, k_d {p['kd']:.2g} m/s, x_s {p['x_s']})", x=0.01, ha="left",
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(a.out + ".png", dpi=150)
    print(f"wrote {a.out}.png, {a.out}_summary.csv, {a.out}_curves.npz")


if __name__ == "__main__":
    main()