"""3D current distribution with a concentration-overpotential boundary condition (galvanostatic, steady state).

Melt: div(kappa grad psi) = 0, kappa uniform, insulating crucible, melt surface and plate tops.
Electrodes: each an equipotential (V_a, V_c = 0). At every surface point the local current density i and local
overpotential eta are tied by the same steady boundary layer as the 1D transient model (electrolysis_interrupt):

    Phi(x_s) = Phi(x_b) -/+ u dPhi_side,   u = i / i_lim(local)          (cathode toward x_lo, anode toward x_hi)
    eta(u)   = (RT/3F)(1 - t_Al) |int_{x_b}^{x_s} Phi'(x)/x dx|,         Phi'(x) = Gamma(x)(1 + 2x)/(1 - x)
    V_a - psi = eta_a(u)  on the anode,   psi - V_c = eta_c(u)  on the cathode  (+ the half-cell melt drop)

Gamma(x) comes from the same activity table as the transient fits, so u = 1 is the liquidus edge (salt forms there).
Beyond u = 1 the surface is held at the limit (steep penalty): those cells are reported as salt-covered.

Local limit, area-free: the transient fixes K*A, i.e. the side's transport capacity in amps,
    cap = i_lim(fitted, per recorded area) x recorded area.
It is spread over the ACTIVE surface in proportion to 1/delta(s):  sum_j i_lim,j dA_j = cap.
Natural convection (optional, per electrode): delta(s) = delta_mean (5/4)(s/H)^(1/4), s = distance from the
leading edge (bottom of the plate for --flow up, melt surface for --flow down); the mean over a vertical face is
delta_mean. The plate's bottom face takes s = h/2 (leading edge, flow up) or s = H (flow down). --flow none: uniform.

Galvanostatic: V_a is chosen at every Newton step so the anode current equals --I exactly (the cathode then carries
the same current by conservation). Each Newton step linearizes eta about the current iterate and solves the melt
(pyamg if installed) twice: once for the offsets and once for unit V_a.

Outputs per current: cell voltage V (no leads), melt resistance R_melt (from dissipation), current-weighted eta_a and
eta_c, shares per face and electrode, peak u and the salt-covered area on each electrode, and an energy check
(V I = P_melt + sum I_j eta_j). --onset bisects for the current at which the first spot reaches u = 1.
Files: <out>_conc.csv (one row per current), <out>_profile.csv (front/back current density vs height, both
electrodes, at the last current), <out>_conc_maps.npz.

Physics capacities (--delta-um, no fitted transport): K = c_T D_Al / delta with D_Al from Nernst-Einstein,
t_Al = 9 F^2 c_T x D_Al / (R T kappa) (K and R note eqs. 3, 7), so per unit area
    i_lim = 3 F K dPhi = t_Al R T kappa dPhi / (3 F x_b delta),     cap = i_lim x active area of that electrode.
The same kappa sets the melt resistance and the transport; --t-al is used for both eta and K. delta is the mean
boundary layer (natural-convection shape from --flow). Use it for the bracket test: run a few delta values per cell and
find the delta range that matches each run's observed stable / unstable currents.

Surface resistance (--r-int, ohm cm2): a linear term r_int * i in series with eta_conc at every surface point, on
both electrodes. It stands for the measured polarization that is not concentration overpotential (about 0.8-1.2
ohm cm2 in ELT-007 / ELT-008; origin unknown). It makes the current distribution more uniform. Outputs report the
total eta (eta_a_V, eta_c_V) and the concentration part (eta_conc_a_V, eta_conc_c_V).

Validation: --box (plates span a closed box, --flow none): uniform u = I/cap, so
    V = I gap/(kappa W H) + eta_a(I/cap_a) + eta_c(I/cap_c)   exactly; the script prints both.

Limitations: insulating crucible only; local equilibrium at the surface (no kinetics); quasi-steady (no transient);
the bottom-face convection is an approximation; capacity is redistributed onto the active faces when some are
blocked (--active).

Usage (lengths in cm):
  python -m mselec.laplace_conc --box --immersion 6 --h 0.5 --kappa 1.1 --table <act.npz> --T-C 650 \\
      --x-b 0.43 --x-lo 0.39 --x-hi 0.45 --t-al <fit t_al> --cap-c 12 --cap-a 10 --I 2,6,10 --out logs/conc_box
  python -m mselec.laplace_conc --name RUN-B --crucible-d 25 --melt-depth 12 --immersion 6 --h 0.25 \\
      --kappa 1.1 --table <act.npz> --T-C 650 --x-b 0.43 --x-lo 0.39 --x-hi 0.45 --t-al <fit t_al> \\
      --cap-c 12 --cap-a 10 --flow-c up --flow-a up --I 2,4,6 --onset --out runs/RUN-B/RUN_B_conc
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

F, RG = 96485.33212, 8.314462618
PENALTY = 1e3


# ------------------------------------------------------------------------------------------------ thermodynamics
class Side:
    """eta(u) for one electrode from Gamma(x): u = i/i_lim in [0, 1]; steep linear extension beyond u = 1."""

    def __init__(self, x, gamma, x_b, x_edge, t_al, T_K, n=40001):
        x, gamma = np.asarray(x, float), np.asarray(gamma, float)
        if not (x.min() <= min(x_b, x_edge) and max(x_b, x_edge) <= x.max()):
            raise SystemExit(f"table x range {x.min():.4f}-{x.max():.4f} does not cover x_b {x_b} .. edge {x_edge}"
                             " (use the wide table, cropped around x_b)")
        if np.any(gamma <= 0):
            raise SystemExit("Gamma <= 0 in the table: crop it first (crop_activity_table.py)")
        xf = np.linspace(min(x_b, x_edge), max(x_b, x_edge), n)
        g = np.interp(xf, x, gamma)
        dphi = g * (1 + 2 * xf) / (1 - xf)
        phi = np.concatenate([[0.0], np.cumsum(0.5 * (dphi[1:] + dphi[:-1]) * np.diff(xf))])
        dj = dphi / xf
        J = np.concatenate([[0.0], np.cumsum(0.5 * (dj[1:] + dj[:-1]) * np.diff(xf))])
        phib, Jb = np.interp(x_b, xf, phi), np.interp(x_b, xf, J)
        self.dPhi = abs(np.interp(x_edge, xf, phi) - phib)
        self.u = np.linspace(0.0, 1.0, 4001)
        target = phib + np.sign(x_edge - x_b) * self.u * self.dPhi
        xs = np.interp(target, phi, xf)
        self.eta_tab = RG * T_K / (3 * F) * (1 - t_al) * np.abs(np.interp(xs, xf, J) - Jb)
        self.deta_tab = np.gradient(self.eta_tab, self.u)
        self.eta1, self.deta1 = float(self.eta_tab[-1]), float(self.deta_tab[-1])

    def eta(self, u):
        u = np.clip(u, 0.0, None)
        return np.where(u <= 1, np.interp(np.minimum(u, 1), self.u, self.eta_tab),
                        self.eta1 + PENALTY * self.deta1 * (u - 1))

    def deta(self, u):
        u = np.clip(u, 0.0, None)
        return np.where(u <= 1, np.interp(np.minimum(u, 1), self.u, self.deta_tab), PENALTY * self.deta1)


from mselec._util import load_gamma


# ------------------------------------------------------------------------------------------------ geometry
def build(a):
    """Half domain (y >= 0 mirror), both electrodes: cathode at x < 0, anode at x > 0."""
    h = a.h / 100.0
    G2, T, W2, H = a.gap / 200.0, a.thickness / 100.0, a.width / 200.0, a.immersion / 100.0
    if a.box:
        Dm, Rc = H, None
        nxh, ny, nz = int(round((G2 + T) / h)), int(round(W2 / h)), int(round(H / h))
    else:
        Dm, Rc = a.melt_depth / 100.0, a.crucible_d / 200.0
        if H >= Dm:
            raise SystemExit("immersion must be less than the melt depth")
        if np.hypot(G2 + T, W2) >= Rc:
            raise SystemExit("electrodes do not fit inside the crucible")
        nxh = ny = int(np.ceil(Rc / h))
        nz = int(round(Dm / h))
    x = (np.arange(-nxh, nxh) + 0.5) * h
    y = (np.arange(ny) + 0.5) * h
    z = (np.arange(nz) + 0.5) * h
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    plate = (Y < W2) & (Z > Dm - H)
    anode = plate & (X > G2) & (X < G2 + T)
    cath = plate & (X < -G2) & (X > -G2 - T)
    inside = np.ones_like(anode) if Rc is None else (X**2 + Y**2 <= Rc**2)
    melt = inside & ~anode & ~cath
    snapped = dict(gap=h * (np.sum(np.abs(x) < G2)), thickness=h * np.sum((x > G2) & (x < G2 + T)),
                   width=2 * h * np.sum(y < W2), immersion=h * np.sum(z > Dm - H), melt_depth=h * nz)
    for k, v in (("gap", a.gap), ("thickness", a.thickness), ("width", a.width), ("immersion", a.immersion)):
        if abs(100 * snapped[k] - v) > 0.02 * v:
            print(f"warning: {k} snapped to {100 * snapped[k]:.3f} cm (asked {v}); refine --h")
    return dict(h=h, x=x, y=y, z=z, Z=Z, anode=anode, cath=cath, melt=melt, Dm=Dm, H=H, snapped=snapped)


def assemble(g, active):
    """Melt-melt Laplacian (kappa = 1, conductance h per link) and the list of electrode-face cells."""
    melt, an, ca, h = g["melt"], g["anode"], g["cath"], g["h"]
    n = int(melt.sum())
    idx = -np.ones(melt.shape, dtype=np.int64)
    idx[melt] = np.arange(n)
    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    F_idx, F_el, F_type, F_iy, F_iz = [], [], [], [], []
    I3 = np.indices(melt.shape)
    for ax in range(3):
        s0 = [slice(None)] * 3
        s1 = [slice(None)] * 3
        s0[ax], s1[ax] = slice(0, -1), slice(1, None)
        s0, s1 = tuple(s0), tuple(s1)
        m0, m1 = melt[s0], melt[s1]
        both = m0 & m1
        i0, i1 = idx[s0][both], idx[s1][both]
        rows += [i0, i1]
        cols += [i1, i0]
        vals += [np.full(i0.size, -h)] * 2
        np.add.at(diag, i0, h)
        np.add.at(diag, i1, h)
        # (melt cell mask, electrode id 0 = anode / 1 = cathode, face name, which slice holds the melt cell)
        if ax == 0:
            cases = [(m0 & an[s1], 0, "front", s0), (m1 & an[s0], 0, "back", s1),
                     (m1 & ca[s0], 1, "front", s1), (m0 & ca[s1], 1, "back", s0)]
        elif ax == 1:
            cases = [(m0 & an[s1], 0, "edge", s0), (m1 & an[s0], 0, "edge", s1),
                     (m0 & ca[s1], 1, "edge", s0), (m1 & ca[s0], 1, "edge", s1)]
        else:
            cases = [(m0 & an[s1], 0, "bottom", s0), (m0 & ca[s1], 1, "bottom", s0)]
        for mask, el, name, sm in cases:
            if name not in active or not mask.any():
                continue
            F_idx.append(idx[sm][mask])
            F_el.append(np.full(mask.sum(), el))
            F_type.append(np.full(mask.sum(), name))
            F_iy.append(I3[1][sm][mask])
            F_iz.append(I3[2][sm][mask])
    rows.append(np.arange(n))
    cols.append(np.arange(n))
    vals.append(diag)
    L = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    fc = dict(idx=np.concatenate(F_idx), el=np.concatenate(F_el), type=np.concatenate(F_type),
              iy=np.concatenate(F_iy), iz=np.concatenate(F_iz))
    return L, n, fc


def weights(g, fc, flow):
    """1/delta_rel per face cell; delta_rel = (5/4)(s/H)^(1/4) along the flow, mean 1 on a vertical face."""
    h, H, Dm = g["h"], g["H"], g["Dm"]
    zc = g["z"][fc["iz"]]
    w = np.ones(len(zc))
    for el in (0, 1):
        fl = flow[el]
        if fl == "none":
            continue
        sel = fc["el"] == el
        vert = sel & (fc["type"] != "bottom")
        bot = sel & (fc["type"] == "bottom")
        s = np.empty(len(zc))
        s[vert] = (zc[vert] - (Dm - H)) if fl == "up" else (Dm - zc[vert])
        s[bot] = h / 2 if fl == "up" else H
        s[sel] = np.clip(s[sel], h / 2, None)
        w[sel] = 1.0 / (1.25 * (s[sel] / H) ** 0.25)
    return w


# ------------------------------------------------------------------------------------------------ solver
def linsolve(A, rhs_list):
    try:
        import pyamg
        ml = pyamg.smoothed_aggregation_solver(A, symmetry="symmetric")
        return [ml.solve(r, tol=1e-11, accel="cg", maxiter=300) for r in rhs_list]
    except ImportError:
        M = sp.diags(1.0 / A.diagonal())
        return [spla.cg(A, r, M=M, rtol=1e-11, maxiter=40000)[0] for r in rhs_list]


def solve_I(I, L, n, fc, kap, h, ilim, sides, i0=None, tol=1e-7, maxit=80, verbose=False, r_int=0.0):
    """Galvanostatic solve at total current I (A, full cell). Half domain carries I/2."""
    Ih = I / 2
    gh = 2 * kap * h                       # half cell of melt between the face-cell centre and the electrode
    Lk = L * kap
    an = fc["el"] == 0
    i = np.full(len(fc["idx"]), Ih / (len(fc["idx"]) / 2 * h * h)) if i0 is None else i0.copy()
    for it in range(maxit):
        u = i / ilim
        eta = np.where(an, sides[0].eta(u), sides[1].eta(u))
        R = np.where(an, sides[0].deta(u), sides[1].deta(u)) / ilim     # d eta / d i (ohm m2)
        b = eta - R * i                    # intercept unchanged by the linear surface resistance
        R = R + r_int                      # total surface slope: concentration + r_int (ohm m2)
        G = 1.0 / (1.0 / gh + R / (h * h))
        A = Lk.copy()
        d = np.zeros(n)
        np.add.at(d, fc["idx"], G)
        A = (A + sp.diags(d)).tocsr()
        r0 = np.zeros(n)
        r1 = np.zeros(n)
        np.add.at(r0, fc["idx"][an], -G[an] * b[an])
        np.add.at(r0, fc["idx"][~an], G[~an] * b[~an])
        np.add.at(r1, fc["idx"][an], G[an])
        p0, p1 = linsolve(A, [r0, r1])
        k = fc["idx"]
        # anode current: sum G (V_a - b - p0 - V_a p1) = Ih
        Va = (Ih + np.sum(G[an] * (b[an] + p0[k[an]]))) / np.sum(G[an] * (1 - p1[k[an]]))
        psi = p0 + Va * p1
        Ij = np.where(an, G * (Va - b - psi[k]), G * (psi[k] - b))
        inew = Ij / (h * h)
        err = np.max(np.abs(inew - i)) / max(np.max(np.abs(inew)), 1e-30)
        i = inew if it < 3 else 0.3 * i + 0.7 * inew if err > 0.1 else inew
        if verbose:
            print(f"    it {it:2d}: V {Va:.5f} V, max u {np.max(inew / ilim):.4f}, change {err:.2e}")
        if err < tol:
            break
    else:
        print(f"  warning: not converged at I = {I} A (last change {err:.2e})")
    u = i / ilim
    eta_conc = np.where(an, sides[0].eta(u), sides[1].eta(u))
    eta = eta_conc + r_int * i             # total surface overpotential
    Ij = i * h * h
    P_melt = float(psi @ (Lk @ psi)) + float(np.sum(Ij**2) / gh)
    return dict(V=Va, psi=psi, i=i, u=u, eta=eta, eta_conc=eta_conc, Ij=Ij, P_melt=P_melt, it=it + 1, err=err)


def summarize(I, s, fc, h, ilim):
    Ih = I / 2
    an = fc["el"] == 0
    out = dict(I_A=I, V_cell_V=s["V"], R_melt_mOhm=1e3 * s["P_melt"] / (2 * Ih**2))
    tot = 0.0
    for el, nm in ((0, "a"), (1, "c")):
        sel = fc["el"] == el
        Ie = s["Ij"][sel].sum()
        out[f"eta_{nm}_V"] = float(np.sum(s["Ij"][sel] * s["eta"][sel]) / Ie)
        out[f"eta_conc_{nm}_V"] = float(np.sum(s["Ij"][sel] * s["eta_conc"][sel]) / Ie)
        tot += np.sum(s["Ij"][sel] * s["eta"][sel])
        for f in ("front", "back", "edge", "bottom"):
            out[f"share_{nm}_{f}"] = float(s["Ij"][sel & (fc["type"] == f)].sum() / Ie)
        out[f"u_max_{nm}"] = float(s["u"][sel].max())
        out[f"salt_area_{nm}_cm2"] = float(2 * 1e4 * h * h * np.sum(s["u"][sel] >= 0.999))
        ii = s["i"][sel]
        out[f"peak_over_mean_{nm}"] = float(ii.max() / (ii.sum() / ii.size))
    out["energy_check_pct"] = float(100 * (s["V"] * Ih - s["P_melt"] - tot) / (s["V"] * Ih))
    out["iterations"] = s["it"]
    return out


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="cell")
    ap.add_argument("--crucible-d", type=float, help="cm, inner diameter")
    ap.add_argument("--melt-depth", type=float, help="cm")
    ap.add_argument("--immersion", type=float, required=True, help="cm")
    ap.add_argument("--gap", type=float, default=5.0, help="cm, face to face")
    ap.add_argument("--width", type=float, default=6.0, help="cm")
    ap.add_argument("--thickness", type=float, default=1.27, help="cm")
    ap.add_argument("--h", type=float, default=0.25, help="cm, grid spacing")
    ap.add_argument("--box", action="store_true", help="validation: plates span a closed box")
    ap.add_argument("--active", default="front,back,edge,bottom", help="faces that carry current (both electrodes)")
    ap.add_argument("--kappa", type=float, required=True, help="S/cm")
    ap.add_argument("--table", required=True, help="activity table .npz (x, gamma, T_C), as used by the fits")
    ap.add_argument("--T-C", type=float, required=True)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--x-b", type=float, required=True)
    ap.add_argument("--x-lo", type=float, required=True, help="cathode-side liquidus edge (nominal_windows)")
    ap.add_argument("--x-hi", type=float, required=True, help="anode-side liquidus edge")
    ap.add_argument("--t-al", type=float, required=True, help="t_Al used in the fits (first-fit CSV)")
    ap.add_argument("--cap-c", type=float, help="A, cathode capacity = fitted i_lim,c x recorded area")
    ap.add_argument("--cap-a", type=float, help="A, anode capacity")
    ap.add_argument("--r-int", type=float, default=0.0,
                    help="ohm cm2, linear surface resistance in series with eta_conc on every face (both electrodes)")
    ap.add_argument("--delta-um", type=float, help="mean boundary layer (um): capacities from physics, not --cap-c/-a")
    ap.add_argument("--flow-c", choices=["none", "up", "down"], default="none",
                    help="cathode boundary-layer flow (up: leading edge at the plate bottom)")
    ap.add_argument("--flow-a", choices=["none", "up", "down"], default="none")
    ap.add_argument("--I", default="", help="A, comma list of cell currents")
    ap.add_argument("--onset", action="store_true", help="bisect for the current where the first spot reaches u = 1")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    T_K = a.T_C + 273.15
    xk, gk = load_gamma(a.table, a.T_C, a.draw)
    sides = (Side(xk, gk, a.x_b, a.x_hi, a.t_al, T_K), Side(xk, gk, a.x_b, a.x_lo, a.t_al, T_K))
    if (a.delta_um is None) == (a.cap_a is None or a.cap_c is None):
        raise SystemExit("give either --delta-um (physics capacities) or both --cap-a and --cap-c (fitted)")

    t0 = time.time()
    g = build(a)
    active = set(a.active.split(","))
    L, n, fc = assemble(g, active)
    h, kap = g["h"], a.kappa * 100.0
    if a.delta_um is not None:
        A_m2 = {el: 2 * h * h * np.sum(fc["el"] == el) for el in (0, 1)}          # active area per electrode
        il = [a.t_al * RG * T_K * kap * sd.dPhi / (3 * F * a.x_b * a.delta_um * 1e-6) for sd in sides]   # A/m2
        a.cap_a, a.cap_c = il[0] * A_m2[0], il[1] * A_m2[1]
        print(f"physics capacities: delta {a.delta_um:.0f} um, t_Al {a.t_al}, kappa {a.kappa} S/cm -> i_lim a/c "
              f"{il[0] / 1e4:.3f}/{il[1] / 1e4:.3f} A/cm2 (mean), cap a/c {a.cap_a:.2f}/{a.cap_c:.2f} A")
    for nm, sd, cap in (("anode", sides[0], a.cap_a), ("cathode", sides[1], a.cap_c)):
        print(f"{nm}: dPhi {sd.dPhi:.4f}, eta(u=1) {1e3 * sd.eta1:.1f} mV, eta'(0) {1e3 * sd.deta_tab[0]:.1f} mV, "
              f"eta(0.5)/[0.5 eta'(0)] {sd.eta(np.array(0.5)) / (0.5 * sd.deta_tab[0]):.3f} (1 = linear), "
              f"capacity {cap:.2f} A")
    w = weights(g, fc, (a.flow_a, a.flow_c))
    ilim = np.empty(len(w))
    for el, cap in ((0, a.cap_a), (1, a.cap_c)):
        sel = fc["el"] == el
        ilim[sel] = (cap / 2) * w[sel] / np.sum(w[sel] * h * h)
    sn = g["snapped"]
    A_act = {el: 2 * 1e4 * h * h * np.sum(fc["el"] == el) for el in (0, 1)}
    print(f"{a.name}: grid {g['melt'].shape}, {n} melt cells, {len(w)} face cells; active area anode "
          f"{A_act[0]:.1f} cm2, cathode {A_act[1]:.1f} cm2; flow c {a.flow_c}, a {a.flow_a}; "
          f"setup {time.time() - t0:.1f} s")

    currents = [float(v) for v in a.I.split(",") if v.strip()]
    rows, last, last_I, iprev = [], None, None, None
    for I in currents:
        t1 = time.time()
        s = solve_I(I, L, n, fc, kap, h, ilim, sides, i0=iprev, verbose=a.verbose, r_int=a.r_int * 1e-4)
        iprev = s["i"]
        r = summarize(I, s, fc, h, ilim)
        rows.append(r)
        last, last_I = s, I
        print(f"I {I:6.2f} A: V {1e3 * r['V_cell_V']:7.1f} mV, R_melt {r['R_melt_mOhm']:.1f} mOhm, eta_a "
              f"{1e3 * r['eta_a_V']:.1f} mV, eta_c {1e3 * r['eta_c_V']:.1f} mV, u_max a/c {r['u_max_a']:.3f}/"
              f"{r['u_max_c']:.3f}, salt a/c {r['salt_area_a_cm2']:.1f}/{r['salt_area_c_cm2']:.1f} cm2, "
              f"front share a/c {100 * r['share_a_front']:.1f}/{100 * r['share_c_front']:.1f} %, energy "
              f"{r['energy_check_pct']:+.3f} %, {r['iterations']} it, {time.time() - t1:.1f} s")
        if a.box:
            sn_ = g["snapped"]
            Rb = sn_["gap"] / (kap * sn_["width"] * sn_["immersion"])
            Vx = (I * Rb + float(sides[0].eta(np.array(I / a.cap_a))) + float(sides[1].eta(np.array(I / a.cap_c)))
                  + 2 * a.r_int * 1e-4 * I / (sn_["width"] * sn_["immersion"]))
            print(f"   box check: exact V {1e3 * Vx:.3f} mV, model {1e3 * r['V_cell_V']:.3f} mV, "
                  f"error {100 * (r['V_cell_V'] / Vx - 1):+.3f} %")

    if a.onset:
        hi = min(a.cap_a, a.cap_c)
        lo = 0.05 * hi
        s = solve_I(hi, L, n, fc, kap, h, ilim, sides, i0=iprev, r_int=a.r_int * 1e-4)
        if max(s["u"].max(), 0) < 1:
            print("onset: no spot reaches u = 1 at the smaller capacity (unexpected)")
        else:
            ip = s["i"]
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                s = solve_I(mid, L, n, fc, kap, h, ilim, sides, i0=ip, r_int=a.r_int * 1e-4)
                ip = s["i"]
                if s["u"].max() >= 1:
                    hi = mid
                else:
                    lo = mid
            s = solve_I(lo, L, n, fc, kap, h, ilim, sides, i0=ip, r_int=a.r_int * 1e-4)
            r = summarize(lo, s, fc, h, ilim)
            r["onset"] = True
            rows.append(r)
            first = "anode" if r["u_max_a"] >= r["u_max_c"] else "cathode"
            print(f"onset: first salt at I = {lo:.3f} A on the {first} (capacities a {a.cap_a:.2f}, c "
                  f"{a.cap_c:.2f} A -> {100 * lo / min(a.cap_a, a.cap_c):.1f} % of the smaller); "
                  f"per active area {lo / A_act[0 if first == 'anode' else 1]:.4f} A/cm2")
            if last is None:
                last, last_I = s, lo

    if not rows:
        return
    import pandas as pd
    pd.DataFrame(rows).to_csv(a.out + "_conc.csv", index=False)
    s = last
    ny, nz = len(g["y"]), len(g["z"])
    maps = {}
    prof = {"z_cm_from_plate_bottom": 100 * (g["z"] - (g["Dm"] - g["H"]))}
    for el, enm in ((0, "anode"), (1, "cathode")):
        for f in ("front", "back"):
            sel = (fc["el"] == el) & (fc["type"] == f)
            M = np.full((ny, nz), np.nan)
            M[fc["iy"][sel], fc["iz"][sel]] = s["i"][sel] / 1e4
            maps[f"{enm}_{f}"] = M
            with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
                __import__("warnings").simplefilter("ignore", RuntimeWarning)
                prof[f"{enm}_{f}_A_cm2"] = np.nanmean(M, axis=0) if sel.any() else np.full(nz, np.nan)
            Mu = np.full((ny, nz), np.nan)
            Mu[fc["iy"][sel], fc["iz"][sel]] = s["u"][sel]
            maps[f"{enm}_{f}_u"] = Mu
    np.savez_compressed(a.out + "_conc_maps.npz", h=h, y=g["y"], z=g["z"], Dm=g["Dm"], H=g["H"],
                        I=last_I, **maps)
    P = pd.DataFrame(prof)
    P = P[P.z_cm_from_plate_bottom > 0]
    P.to_csv(a.out + "_profile.csv", index=False)
    print(f"wrote {a.out}_conc.csv, {a.out}_profile.csv, {a.out}_conc_maps.npz  ({time.time() - t0:.0f} s total)")


if __name__ == "__main__":
    main()