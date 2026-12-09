"""Current-interrupt relaxation of an Al | melt | Al cell, fitted by simul-solve collocation.

Model (see the equations write-up): two boundary layers, cathode and anode, each on a scaled coordinate
z = distance / delta in [0, 1] (0 = bulk edge, 1 = electrode). In each layer

    c_T dx/dt = -dN/dz / delta,     N = -c_T D_Al (1 - t(x)) dPhi/dz / delta + t(x) i_z / (3F)
    t(x) = 9x / (9x + r (1 - x)),   r = u_M / u_Al,   D_Al = RT u_Al
    x(0) = x_b (Dirichlet),         N(1) = i_z / (3F) (all current carried by Al3+ at the electrode)

discretized with conservative finite volumes (fluxes at faces, half cell at the electrode). The window starts at the
interrupt, so i_z = 0 inside it; the state at t = 0 is the steady state of the preceding pulse at current density
i_on (Phi linear across each layer, eqs. 8-9), imposed as the initial condition.

Observations
    V_on  (one value)  = I_on R_Omega + eta_a + eta_c + i_on * layer ohmic correction + V0, at the steady state
    V(t)  (t > 0)      = eta_a(t) + eta_c(t) + V0
    eta  = (RT/3F) * integral of (1 - t(x)) Phi'(x)/x dx between x_b and the surface composition
    R_Omega = R_leads + k_cell / kappa(x_b),   kappa(x) = F^2 c_T u_Al (9x + r(1 - x))

R_leads and k_cell come from the reference-melt calibration; tying R_Omega to the mobilities is what lets one
transient separate D_Al, r and delta (note, eq. 5). Without it (--free-R) r is not identifiable.

Parameters: D_Al, r, delta (both electrodes; --asymmetric gives delta_c and delta_a), V0 (--offset).

Thermodynamics: Gamma(x) from an activity table (.npz from jax_activity_table.py) at one temperature, or a constant
Gamma for testing. Phi is evaluated as a cubic Hermite spline with exact knot derivatives; everything is JAX.

Modes
    --synthetic   simulate an interrupt with known parameters (forward solve), add noise, fit it back
    --csv FILE    fit a measured relaxation: columns t_s (s after the interrupt), V (V); plus --V-on and --i-on
"""

import argparse
import os
import sys
import time

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from simul_solve import Network, Mesh, Solver  # noqa: E402  (pip install simul-solve from GitHub)
from simul_solve.boundary import Dirichlet  # noqa: E402
from simul_solve import transforms as tr  # noqa: E402

F, RG = 96485.33212, 8.314462618
GL_X, GL_W = (jnp.asarray(a) for a in np.polynomial.legendre.leggauss(24))


class FoKLTransport:
    """Composition dependence of D_Al as a FoKL GP in Phi, evaluated by FoKL's JAX evaluator:

        D_Al(Phi) = D_Al,0 * g(Phi),   g = exp( sum_{n=1..N} b_n phi_n(u) ),   u = (Phi - Phi_lo) / (Phi_hi - Phi_lo)

    The GP is a FoKLSpec (FoKL >= modular-refactor): one input (Phi, physical units), bounds [Phi_lo, Phi_hi],
    clip=True (g is constant outside the bounds), link='exp', and mtx = [[1], ..., [N]] (the first N basis
    functions of the kernel). FoKL's intercept beta_0 is held at 0 here: the level ln D_Al,0 is carried by the
    model's D_eff (D_eff = D_Al,0 (1 - t_Al)), so the GP only adds the shape. The shape coefficients are model
    parameters b1..bN.

    With D varying, the steady layer is linear in Psi(Phi) = int g dPhi (not in Phi); Psi is tabulated on psi_grid.
    """

    def __init__(self, n, phi_lo, phi_hi, psi_grid, kernel="Bernoulli Polynomials"):
        from FoKL.spec import FoKLSpec  # pip install -e the FoKL-GPy fork, branch modular-refactor
        from FoKL.evaluate_jax import jax_evaluate, getKernels_phis
        n_basis = len(getKernels_phis(kernel))
        if not 1 <= n <= n_basis:  # FoKLSpec does not check this yet; JAX would clamp the index silently
            raise ValueError(f"{kernel} has {n_basis} basis functions; asked for {n}")
        self.n = n
        self.spec = FoKLSpec(kernel=kernel, mtx=[[k + 1] for k in range(n)], bounds=[[float(phi_lo), float(phi_hi)]],
                             clip=True, link="exp")
        self._g = jax_evaluate(self.spec)
        lin = FoKLSpec(kernel=kernel, mtx=self.spec.mtx, bounds=self.spec.bounds, clip=True, link="identity")
        self._lin = jax_evaluate(lin)
        self.phi_lo, self.phi_hi = float(phi_lo), float(phi_hi)
        self.psi_grid = jnp.asarray(psi_grid)  # Phi values spanning the activity table

    def names(self):
        return [f"b{k + 1}" for k in range(self.n)]

    def betas(self, p):
        """FoKL beta vector [beta_0 = 0, b1, ..., bN]."""
        return jnp.concatenate([jnp.zeros(1), jnp.stack([jnp.asarray(p[nm], float) for nm in self.names()])])

    def g(self, phi, p):
        """D_Al(Phi) / D_Al,0, any array shape."""
        phi = jnp.asarray(phi, float)
        return self._g(jnp.reshape(phi, (-1,)), self.betas(p)).reshape(phi.shape)

    def design(self, phi):
        """(m, N) basis values phi_n(u) at the Phi values (log g = design @ b). Numpy, for reporting."""
        phi = np.atleast_1d(np.asarray(phi, float))
        return np.asarray(self._lin(jnp.asarray(phi), jnp.eye(self.n + 1)))[:, 1:]

    def psi(self, p):
        """Psi on psi_grid (cumulative trapezoid of g dPhi), zero at the grid start."""
        gv = self.g(self.psi_grid, p)
        return jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (gv[1:] + gv[:-1]) * jnp.diff(self.psi_grid))])


class PorousLayer:
    """A thin region next to the electrode where Al species diffuse more slowly: a rough or porous deposit, a crust.

    D is multiplied by f (= porosity/tortuosity, 0 < f <= 1 physically) over a thickness L next to the electrode,
    in series with the rest of the boundary layer. On the layer coordinate z (0 = bulk edge, 1 = electrode) the
    multiplier is a smooth step, 1 - (1 - f) s((z - z_L)/w), z_L = 1 - L/delta, s the logistic function and w about
    half a grid cell, so the model stays smooth in L and delta. Parameters L_p (m) and f_p, shared by all pulses;
    side 'both', 'cathode' or 'anode' says which electrodes carry the layer. In steady state the layer adds a series
    resistance to transport: delta_eff = delta + L (1/f - 1), K = c_T D / delta_eff.
    """

    def __init__(self, side="both", width_cells=0.5):
        if side not in ("both", "cathode", "anode"):
            raise ValueError(f"porous side {side!r}: use both, cathode or anode")
        self.side, self.width_cells = side, width_cells

    @staticmethod
    def names():
        return ["L_p", "f_p"]

    def on(self, side):
        return self.side == "both" or self.side == side

    def factor(self, z, delta, h, p):
        zL = 1.0 - p["L_p"] / delta
        return 1.0 - (1.0 - p["f_p"]) * jax.nn.sigmoid((z - zL) / (self.width_cells * h))


# ----------------------------------------------------------------------------------------------- thermodynamics
class JaxThermo:
    """Phi'(x) = Gamma(x)(1+2x)/(1-x) with Gamma linear between table points; Phi as a cubic Hermite spline through
    exact knot values and derivatives. Phi_inv by Newton iteration."""

    def __init__(self, x, gamma, refine=20):
        x, gamma = np.asarray(x, float), np.asarray(gamma, float)
        if np.any(gamma <= 0):
            raise ValueError("Gamma must be positive")
        self.xk, self.gk = jnp.asarray(x), jnp.asarray(gamma)
        dphi = gamma * (1 + 2 * x) / (1 - x)
        # knot values of Phi by fine trapezoid integration of the same Phi'(x)
        xf = np.linspace(x[0], x[-1], (len(x) - 1) * refine + 1)
        gf = np.interp(xf, x, gamma)
        df = gf * (1 + 2 * xf) / (1 - xf)
        phif = np.concatenate([[0.0], np.cumsum(0.5 * (df[1:] + df[:-1]) * np.diff(xf))])
        self.pk, self.dk = jnp.asarray(np.interp(x, xf, phif)), jnp.asarray(dphi)
        self.lo, self.hi = float(x[0]), float(x[-1])

    def dphi(self, x):
        return jnp.interp(x, self.xk, self.gk) * (1 + 2 * x) / (1 - x)

    def phi(self, x):
        xk = self.xk
        k = jnp.clip(jnp.searchsorted(xk, x, side="right") - 1, 0, xk.shape[0] - 2)
        h = xk[k + 1] - xk[k]
        s = (x - xk[k]) / h
        h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
        h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
        return h00 * self.pk[k] + h10 * h * self.dk[k] + h01 * self.pk[k + 1] + h11 * h * self.dk[k + 1]

    def phi_inv(self, target, x0, iters=40):
        x = jnp.broadcast_to(jnp.asarray(x0, float), jnp.shape(target))
        step = lambda _, x: jnp.clip(x - (self.phi(x) - target) / self.dphi(x), self.lo, self.hi)
        return jax.lax.fori_loop(0, iters, step, x)


def load_gamma(path, T_C, draw):
    Z = np.load(path, allow_pickle=True)
    k = int(np.argmin(np.abs(np.asarray(Z["T_C"], float) - T_C)))
    if abs(float(Z["T_C"][k]) - T_C) > 1e-6:
        raise SystemExit(f"table has no temperature {T_C} C (has {list(Z['T_C'])})")
    return np.asarray(Z["x"], float), np.asarray(Z["gamma"], float)[draw, k]


# --------------------------------------------------------------------------------------------------------- physics
class Cell:
    """Everything that depends on the physics, as functions of theta (parameters + constants, physical units)."""

    def __init__(self, thermo, n_z, transport=None, porous=None):
        self.th, self.n_z, self.h = thermo, n_z, 1.0 / (n_z - 1)
        self.zeta = jnp.linspace(0.0, 1.0, n_z)
        self.zf = 0.5 * (self.zeta[1:] + self.zeta[:-1])  # face positions
        self.transport = transport  # None: D_Al constant across the layer (method note); else a FoKLTransport
        self.porous = porous  # None, or a PorousLayer
        if transport is not None and porous is not None:
            raise ValueError("composition-dependent D and a porous layer together are not implemented")

    def face_factor(self, delta, p, side):
        """D multiplier at the cell faces (1 without a porous layer on this side)."""
        if self.porous is None or side is None or not self.porous.on(side):
            return 1.0
        return self.porous.factor(self.zf, delta, self.h, p)

    @staticmethod
    def t_al(x, p):
        if "t_fixed" in p:  # lumped mode: t_Al a constant
            return p["t_fixed"] * jnp.ones_like(jnp.asarray(x, float))
        return 9 * x / (9 * x + p["r"] * (1 - x))

    @staticmethod
    def D_al(p):
        return p["D_eff"] / (1 - p["t_fixed"]) if "D_eff" in p else p["D_Al"]

    def kappa(self, x, p):
        u_al = self.D_al(p) / (RG * p["T"])
        return F**2 * p["c_T"] * u_al * (9 * x + p["r"] * (1 - x))

    def R_ohm(self, p):
        if "R" in p:
            return p["R"]
        return p["R_free"] if "R_free" in p else p["R_leads"] + p["k_cell"] / self.kappa(p["x_b"], p)

    def eta(self, x_from, x_to, p):
        """(RT/3F) integral_{x_from}^{x_to} (1 - t(x)) Phi'(x)/x dx, by Gauss-Legendre."""
        half, mid = 0.5 * (x_to - x_from), 0.5 * (x_to + x_from)
        xq = mid[..., None] + half[..., None] * GL_X
        f = (1 - self.t_al(xq, p)) * self.th.dphi(xq) / xq
        return RG * p["T"] / (3 * F) * half * jnp.sum(GL_W * f, axis=-1)

    def layer_rhs(self, x, i_z, delta, p, side=None):
        """dx/dt on the nodes of one layer (node 0 is Dirichlet; its value is overwritten by the masking)."""
        phi = self.th.phi(x)
        xf = 0.5 * (x[..., 1:] + x[..., :-1])
        tf = self.t_al(xf, p)
        iz = jnp.reshape(i_z, i_z.shape + (1,) * (x.ndim - jnp.ndim(i_z)))
        gf = 1.0 if self.transport is None else self.transport.g(0.5 * (phi[..., 1:] + phi[..., :-1]), p)
        gf = gf * self.face_factor(delta, p, side)
        Nf = (-p["c_T"] * self.D_al(p) * gf * (1 - tf) * (phi[..., 1:] - phi[..., :-1]) / (delta * self.h)
              + tf * iz / (3 * F))
        N_el = iz / (3 * F) * jnp.ones_like(Nf[..., -1:])
        div_int = (Nf[..., 1:] - Nf[..., :-1]) / self.h
        div_el = (N_el - Nf[..., -1:]) / (0.5 * self.h)
        div = jnp.concatenate([jnp.zeros_like(Nf[..., :1]), div_int, div_el], axis=-1)
        return -div / (p["c_T"] * delta)

    def steady(self, i_z, delta, p, side=None):
        """Phi linear across the layer at current density i_z (cathode +i, anode -i); with a porous layer, Phi's
        slope on each face is 1/factor (the discrete steady state of layer_rhs, so the initial state is exact)."""
        ff = self.face_factor(delta, p, side)
        zc = self.zeta if self.porous is None else jnp.concatenate(
            [jnp.zeros(1), jnp.cumsum(self.h / jnp.broadcast_to(ff, self.zf.shape))])
        step = i_z * zc * delta / (3 * F * p["c_T"] * self.D_al(p))
        if self.transport is None:
            target = self.th.phi(p["x_b"]) - step
        else:  # linear in Psi = int g dPhi
            grid, psi = self.transport.psi_grid, self.transport.psi(p)
            psi_b = jnp.interp(self.th.phi(p["x_b"]), grid, psi)
            target = jnp.interp(psi_b - step, psi, grid)
        return self.th.phi_inv(target, p["x_b"])

    def layer_ohmic(self, x, delta, p):
        """integral over the layer of (1/kappa(x) - 1/kappa(x_b)) dz, trapezoid over the nodes.
        Zero in lumped mode (no mobilities to give kappa(x)); it is then absorbed into R."""
        if "t_fixed" in p:
            return jnp.zeros(x.shape[:-1])
        g = 1 / self.kappa(x, p) - 1 / self.kappa(p["x_b"], p)
        return delta * self.h * (jnp.sum(g, axis=-1) - 0.5 * (g[..., 0] + g[..., -1]))


def deltas(p):
    return (p["delta_c"], p["delta_a"]) if "delta_c" in p else (p["delta"], p["delta"])


# ----------------------------------------------------------------------------------------------------- model build
def to_x(X, p):
    """Scaled states U = (x - x_b) / S -> compositions x."""
    return {k: p["x_b"] + p["S"] * v for k, v in X.items()}


def build(cell, t_nodes, consts, args):
    n_t, n_z = len(t_nodes), cell.n_z
    net = Network()
    dom = [{"Physics Min Max": [float(t_nodes[0]), float(t_nodes[-1])]}, {"Physics Min Max": [0.0, 1.0]}]
    net.create_states(["Xc", "Xa"], [["t", "z"], ["t", "z"]], [dom, dom],
                      [{"Num PLP": n_t, "Num DLP": 0}] * 2, [[{"Num PLP": n_t}, {"Num PLP": n_z}]] * 2)
    base = ["R", "D_eff"] if args.mode == "lumped" else ["D_Al", "r"] + (["R_free"] if args.free_R else [])
    names = base + (["delta_c", "delta_a"] if args.asymmetric else ["delta"]) + (["V0"] if args.offset else [])
    if cell.transport is not None:
        names = names + cell.transport.names()
    if cell.porous is not None:
        names = names + cell.porous.names()
    transforms = {"R": tr.Log(0.1), "D_eff": tr.Log(1e-9), "D_Al": tr.Log(1e-9), "r": tr.Log(10.0), "delta": tr.Log(1e-3), "delta_c": tr.Log(1e-3),
                  "delta_a": tr.Log(1e-3), "V0": tr.Identity(1e-3), "R_free": tr.Log(0.1), "L_p": tr.Log(1e-5),
                  "f_p": tr.Log(0.1)}
    transforms.update({nm: tr.Identity(1.0) for nm in names if nm.startswith("b") and nm[1:].isdigit()})
    net.create_parameters(names, transforms={n: transforms[n] for n in names})
    net.set_constants(consts)
    Mesh({"spacing": "Custom"}).build_from_network(net, custom_spacing_physics={"t": np.asarray(t_nodes)})

    for s in ("Xc", "Xa"):
        net.set_boundary_condition(s, "z", (Dirichlet(0.0), None))  # x = x_b at the bulk edge
    net.set_initial_condition("Xc", lambda p, u: (cell.steady(p["i_on"], deltas(p)[0], p, "cathode") - p["x_b"]) / p["S"])
    net.set_initial_condition("Xa", lambda p, u: (cell.steady(-p["i_on"], deltas(p)[1], p, "anode") - p["x_b"]) / p["S"])

    zero = lambda t: jnp.zeros_like(t)  # current off inside the window
    net.set_physics_equation("Xc", lambda t, X, p, u, ops:
                             cell.layer_rhs(p["x_b"] + p["S"] * X["Xc"], zero(t), deltas(p)[0], p, "cathode") / p["S"])
    net.set_physics_equation("Xa", lambda t, X, p, u, ops:
                             cell.layer_rhs(p["x_b"] + p["S"] * X["Xa"], -zero(t), deltas(p)[1], p, "anode") / p["S"])
    net.discretize()
    return net


def v_off(cell, X, p):
    """X: scaled states (as stored in the network)."""
    X = to_x(X, p)
    xb = jnp.asarray(p["x_b"])
    return (cell.eta(xb * jnp.ones_like(X["Xa"][:, -1]), X["Xa"][:, -1], p)
            + cell.eta(X["Xc"][:, -1], xb * jnp.ones_like(X["Xc"][:, -1]), p) + p.get("V0", 0.0))


def v_on(cell, X, p):
    dc, da = deltas(p)
    Xx = to_x(X, p)
    ohm = p["i_on"] * (cell.layer_ohmic(Xx["Xc"], dc, p) + cell.layer_ohmic(Xx["Xa"], da, p))
    return p["i_on"] * p["area"] * cell.R_ohm(p) + v_off(cell, X, p) + ohm


def add_data(net, cell, t_obs, V_obs, V_on_obs, sigma):
    net.add_observation("V_off", lambda t, X, p, u, ops: v_off(cell, X, p), t_obs, V_obs, sigma=sigma)
    net.add_observation("V_on", lambda t, X, p, u, ops: v_on(cell, X, p), [0.0], [V_on_obs], sigma=sigma)


# ------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--csv", help="measured relaxation: t_s (s after interrupt), V")
    ap.add_argument("--V-on", type=float, help="measured on-voltage just before the interrupt (V)")
    ap.add_argument("--i-on", type=float, default=200.0, help="current density before the interrupt (A/m^2)")
    ap.add_argument("--area", type=float, default=1e-3, help="electrode area (m^2)")
    ap.add_argument("--table", help="activity table .npz; default constant Gamma")
    ap.add_argument("--gamma", type=float, default=7.9, help="constant Gamma when no table is given")
    ap.add_argument("--T-C", type=float, default=646.0)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--x-b", type=float, default=0.47)
    ap.add_argument("--c-T", type=float, default=3.0e4, help="mol/m^3")
    ap.add_argument("--k-cell", type=float, default=10.0, help="cell constant (1/m), from calibration")
    ap.add_argument("--R-leads", type=float, default=0.05, help="Ohm, from calibration")
    ap.add_argument("--asymmetric", action="store_true", help="separate delta_c and delta_a")
    ap.add_argument("--offset", action="store_true", help="fit a constant voltage offset V0")
    ap.add_argument("--free-R", action="store_true", help="calibrated mode: R_Omega free instead of tied")
    ap.add_argument("--mode", choices=["lumped", "calibrated"], default="lumped",
                    help="lumped: fit R, D_eff = D_Al(1-t), delta with t_Al fixed (--t-al); "
                         "calibrated: fit D_Al, r = u_M/u_Al, delta with R tied to the calibration")
    ap.add_argument("--t-al", type=float, default=0.28, help="fixed t_Al in lumped mode")
    ap.add_argument("--obs-hz", type=float, default=100.0, help="synthetic sampling rate")
    ap.add_argument("--n-z", type=int, default=41)
    ap.add_argument("--n-t", type=int, default=121)
    ap.add_argument("--t-end", type=float, default=120.0)
    ap.add_argument("--sigma", type=float, default=2e-4, help="voltage noise sd (V)")
    ap.add_argument("--state-scale", type=float, default=1e-3,
                    help="S: states are U = (x - x_b)/S, so they are order one")
    ap.add_argument("--p-weights", default="1e2,1e4,1e6,1e8",
                    help="physics (and initial/boundary) weights, increased in stages; each stage starts from the last")
    ap.add_argument("--maxiter", type=int, default=20000, help="per stage")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if not (a.synthetic or a.csv):
        ap.error("choose --synthetic or --csv")

    if a.table:
        xk, gk = load_gamma(a.table, a.T_C, a.draw)
    else:
        xk = np.linspace(0.25, 0.62, 400)
        gk = np.full_like(xk, a.gamma)
    cell = Cell(JaxThermo(xk, gk), a.n_z)
    consts = {"x_b": a.x_b, "T": a.T_C + 273.15, "c_T": a.c_T, "k_cell": a.k_cell, "R_leads": a.R_leads,
              "i_on": a.i_on, "area": a.area}
    if a.mode == "lumped":
        consts["t_fixed"] = a.t_al
    consts["S"] = a.state_scale
    t_nodes = np.concatenate([[0.0], np.geomspace(5e-3, a.t_end, a.n_t - 1)])

    if a.synthetic:
        from simul_solve.forward import ForwardSolver
        truth = {"R": 0.068, "D_eff": 0.72e-9} if a.mode == "lumped" else {"D_Al": 1.0e-9, "r": 20.0}
        truth.update({"delta_c": 1.0e-3, "delta_a": 0.8e-3} if a.asymmetric else {"delta": 1.0e-3})
        if a.offset:
            truth["V0"] = 0.040
        if a.free_R:
            truth["R_free"] = 0.07
        net = build(cell, t_nodes, consts, a)
        rng = np.random.default_rng(a.seed)
        t_obs = np.arange(1.0 / a.obs_hz, a.t_end, 1.0 / a.obs_hz)
        X = ForwardSolver(net, rtol=1e-10, atol=1e-13).solve(truth, t_eval=np.concatenate([[0.0], t_obs]))
        p_full = net._theta_full(truth)
        V_all = np.asarray(v_off(cell, X, p_full))
        V_on_obs = float(v_on(cell, {k: v[:1] for k, v in X.items()}, p_full)[0]) + rng.normal(0, a.sigma)
        V_obs = V_all[1:] + rng.normal(0, a.sigma, t_obs.size)
        x_c0 = a.x_b + a.state_scale * float(X["Xc"][0, -1])
        print(f"truth: {truth}")
        kap = f"{float(cell.kappa(a.x_b, p_full)):.1f} S/m" if "r" in p_full else "n/a (lumped)"
        print(f"  t_Al(x_b) = {float(cell.t_al(a.x_b, p_full)):.3f}, kappa = {kap}, "
              f"R_Omega = {float(cell.R_ohm(p_full)):.4f} Ohm, x_c(0) = {x_c0:.5f}, "
              f"eta_tot(0) = {1e3 * (V_all[0] - truth.get('V0', 0.0)):.2f} mV, V_on = {V_on_obs:.4f} V")
        guess = {"R": 0.09, "D_eff": 0.45e-9} if a.mode == "lumped" else {"D_Al": 0.6e-9, "r": 10.0}
        guess.update({"delta_c": 0.7e-3, "delta_a": 0.7e-3} if a.asymmetric else {"delta": 0.7e-3})
        if a.offset:
            guess["V0"] = 0.0
        if a.free_R:
            guess["R_free"] = 0.1
    else:
        d = np.genfromtxt(a.csv, delimiter=",", names=True)
        t_obs, V_obs = np.asarray(d["t_s"], float), np.asarray(d["V"], float)
        keep = (t_obs > 0) & (t_obs < a.t_end)
        t_obs, V_obs = t_obs[keep], V_obs[keep]
        if a.V_on is None:
            ap.error("--csv needs --V-on")
        V_on_obs, truth = a.V_on, None
        guess = {"R": 0.1, "D_eff": 1e-9} if a.mode == "lumped" else {"D_Al": 1e-9, "r": 10.0}
        guess.update({"delta_c": 1e-3, "delta_a": 1e-3} if a.asymmetric else {"delta": 1e-3})
        if a.offset:
            guess["V0"] = float(np.median(V_obs[-20:]))
        if a.free_R:
            guess["R_free"] = 0.1

    print("building the fit ...", flush=True)
    net = build(cell, t_nodes, consts, a)
    add_data(net, cell, t_obs, V_obs, V_on_obs, a.sigma)
    from simul_solve.forward import ForwardSolver
    t0 = time.time()
    p = ForwardSolver(net).initial_guess(guess)
    print(f"initial guess by forward solve: {time.time() - t0:.1f} s; fitting ...", flush=True)
    t0 = time.time()
    for w in (float(v) for v in a.p_weights.split(",")):
        net.p_weight = net.ic_weight = net.bc_weight = w
        solver = Solver(net, "l-bfgs", {"maxiter": a.maxiter, "atol": 1e-9})
        p = solver.fit(p)
        _, th_s = net._flat_to_vec(p)
        L = {k: float(v) for k, v in net.loss_terms(p).items()}
        print(f"  weight {w:.0e}: {solver.result['iterations']} it, grad {solver.result['grad_norm']:.1e}, "
              f"data {L['data']:.1f}, physics {L['physics']:.2e} | "
              + ", ".join(f"{n} {float(v):.4g}" for n, v in th_s.items()), flush=True)
    jax.block_until_ready(p)
    Xf, th = net._flat_to_vec(p)
    L = {k: float(v) for k, v in net.loss_terms(p).items()}
    pf = net._theta_full(th)
    print(f"\ncollocation: {time.time() - t0:.1f} s, {solver.result}")
    print(f"loss terms: {L}  (data term ~ number of samples = {t_obs.size + 1} at the noise level)")
    print(f"\n{'parameter':>10} {'fit':>12} {'guess':>12}" + (f" {'truth':>12} {'rel. err':>9}" if truth else ""))
    for n in th:
        line = f"{n:>10} {float(th[n]):>12.5g} {guess[n]:>12.5g}"
        if truth:
            line += f" {truth[n]:>12.5g} {float(th[n]) / truth[n] - 1 if truth[n] else float(th[n]):>+9.2e}"
        print(line)
    kap = f"{float(cell.kappa(a.x_b, pf)):.2f} S/m" if "r" in pf else "n/a (lumped)"
    print(f"\nderived: t_Al(x_b) = {float(cell.t_al(a.x_b, pf)):.4f}, kappa = {kap}, "
          f"R_Omega = {float(cell.R_ohm(pf)):.5f} Ohm, K_c = {a.c_T * float(cell.D_al(pf)) / float(deltas(pf)[0]):.4g}, "
          f"K_a = {a.c_T * float(cell.D_al(pf)) / float(deltas(pf)[1]):.4g} mol/m^2/s")
    resid = (np.asarray(v_off(cell, net.states_at(jnp.asarray(t_obs), Xf, net.node_rhs(net.t_nodes, Xf, pf)), pf))
             - V_obs)
    print(f"voltage residual: rms {1e3 * np.sqrt(np.mean(resid**2)):.3f} mV (noise sd {1e3 * a.sigma:.3f} mV)")


if __name__ == "__main__":
    main()