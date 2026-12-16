"""Bath objective: transport-limited current with composition-dependent conductivity and Al transference.

Objective (constrained, T fixed):
    maximize  i_max = t_Al * R*T * kappa * min(dPhi_c, dPhi_a) / (3 F x_b delta)
from K = c_T D_Al / delta (K and R note eq. 3) and t_Al = 9 F^2 c_T x D_Al / (R T kappa) (eq. 7); c_T cancels.
Constraints (reported; thresholds optional until the production FEA sets them):
    superheat  T - T_liq >= dT_min
    window     W >= W_min                         (from the existing window pipeline, passed in)
    uniformity u = (1 - t_Al)/t_Al >= u_min        (Wa_conc = u * delta / L; delta/L from production)
    ohmic      i * gap / kappa <= V_max           (gap from production)
Uncertainty: t_Al and kappa are sampled from their priors; results are quantiles and P(feasible).

Priors (assumptions, all replaceable):
  t_Al:  lognormal, median 0.26*exp(13*(x-0.5)), anchored on Hittorf non-Na shares in Na-AlF3 melts
         (0.01 at x=0.25, 0.26 at x=0.5; K and R note). Those are an UPPER bound for Al, and in another frame:
         sd ln(2.5).
  kappa: Apisarov et al. 2010 (Russ. J. Electrochem. 46, 633), Table 2 Arrhenius fits at CR 1.3, interpolated in
         NaF/(NaF+KF); CR correction +9 % per 0.2 CR (their text); LiF: x1+0.3*x_LiF (assumed, no data); sd ln(1.15),
         ln(1.3) if LiF > 0.05 or out of the fitted range.
"""
import numpy as np

F, R = 96485.332, 8.314462
# Apisarov Table 2, CR 1.3: y = NaF/(NaF+KF) molar, ln kappa[S/cm] = A - B/T
_AP = np.array([[0.00, 2.535, 2500], [0.14, 2.655, 2593], [0.28, 2.379, 2285],
                [0.54, 2.411, 2296], [0.79, 2.096, 1933], [1.00, 2.125, 1944]])


def t_al_prior(x):
    return 0.26 * np.exp(13.0 * (np.asarray(x, float) - 0.5)), np.log(2.5)


def kappa_prior(comp, T_K):
    """comp: mole fractions dict with KF, NaF, LiF, AlF3 (others ignored but flagged). Returns (S/m median, log sd, notes)."""
    kf, naf, lif, alf3 = (comp.get(k, 0.0) for k in ("KF", "NaF", "LiF", "AlF3"))
    other = sum(v for k, v in comp.items() if k not in ("KF", "NaF", "LiF", "AlF3"))
    y = naf / (naf + kf) if naf + kf > 0 else 1.0
    A = np.interp(y, _AP[:, 0], _AP[:, 1]); B = np.interp(y, _AP[:, 0], _AP[:, 2])
    k = np.exp(A - B / T_K)
    cr = (kf + naf + lif) / alf3
    k *= 1 + 0.45 * np.clip(cr - 1.3, -0.3, 0.5)
    k *= 1 + 0.3 * lif
    notes = []
    sd = np.log(1.15)
    if lif > 0.05: notes.append("LiF effect assumed"); sd = np.log(1.3)
    if not 1.2 <= cr <= 1.6: notes.append(f"CR {cr:.2f} outside 1.3-1.5 data"); sd = np.log(1.3)
    if other > 0.01: notes.append(f"{other:.2f} of non-KF/NaF/LiF/AlF3 ignored"); sd = np.log(1.4)
    return 100 * k, sd, notes


def phi_table(x, lna):
    """Gamma = dln a/dln x; Phi' = Gamma(1+2x)/(1-x); Phi = cumulative integral. x ascending."""
    G = x * np.gradient(lna, x)
    dphi = G * (1 + 2 * x) / (1 - x)
    phi = np.concatenate([[0.0], np.cumsum(0.5 * (dphi[1:] + dphi[:-1]) * np.diff(x))])
    return G, phi


def window_dphi(x, phi, x_b, x_lo, x_hi):
    p = lambda z: np.interp(z, x, phi)
    return p(x_b) - p(x_lo), p(x_hi) - p(x_b)


def evaluate(x_b, x_lo, x_hi, x, lna, comp, T_C=650.0, T_liq_C=None, W=None, delta=130e-6,
             gap=None, i_target=None, dT_min=40.0, W_min=None, u_min=None, V_max=None, n=4000, seed=0):
    T = T_C + 273.15
    _, phi = phi_table(np.asarray(x, float), np.asarray(lna, float))
    dc, da = window_dphi(x, phi, x_b, x_lo, x_hi)
    dmin = min(dc, da)
    rng = np.random.default_rng(seed)
    t_med, t_sd = t_al_prior(x_b); k_med, k_sd, notes = kappa_prior(comp, T)
    t = np.clip(t_med * np.exp(t_sd * rng.standard_normal(n)), 1e-4, 0.95)
    k = k_med * np.exp(k_sd * rng.standard_normal(n))
    i = t * R * T * k * dmin / (3 * F * x_b * delta) / 1e4          # A/cm^2
    u = (1 - t) / t
    feas = np.ones(n, bool)
    if T_liq_C is not None: feas &= (T_C - T_liq_C) >= dT_min
    if W is not None and W_min is not None: feas &= W >= W_min
    if u_min is not None: feas &= u >= u_min
    if V_max is not None and gap is not None:
        feas &= (i_target if i_target else i) * 1e4 * gap / k <= V_max
    q = lambda a: np.percentile(a, [5, 50, 95])
    return dict(dPhi_c=dc, dPhi_a=da, limiting="cathode" if dc < da else "anode",
                t_Al_med=t_med, kappa_med_Spcm=k_med / 100, i_max_q=q(i), u_q=q(u),
                superheat=None if T_liq_C is None else T_C - T_liq_C, W=W, P_feasible=feas.mean(),
                i_eff_mean=float((i * feas).mean()), notes=notes)


def from_act(npz_path, T_C=650.0):
    """Read an activity table (keys x, T_C, lna[1,nT,nx], edge_x, edge_T_C, edge_side). Returns x, lna, edges."""
    z = np.load(npz_path, allow_pickle=True)
    Ts = np.atleast_1d(z["T_C"]); j = int(np.argmin(np.abs(Ts - T_C)))
    x = np.asarray(z["x"], float); lna = np.asarray(z["lna"], float)[0, j]
    o = np.argsort(x); x, lna = x[o], lna[o]
    ok = np.isfinite(lna); x, lna = x[ok], lna[ok]
    m = np.isclose(np.atleast_1d(z["edge_T_C"]).astype(float), Ts[j])
    ex = np.atleast_1d(z["edge_x"]).astype(float)[m]; es = np.atleast_1d(z["edge_side"])[m]
    return x, lna, float(Ts[j]), ex, es


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Evaluate the bath objective for one bath from its activity table.")
    ap.add_argument("act"); ap.add_argument("--xb", type=float, required=True)
    ap.add_argument("--comp", required=True, help="e.g. KF=0.40,NaF=0.05,LiF=0.10,AlF3=0.45")
    ap.add_argument("--tliq", type=float); ap.add_argument("--W", type=float)
    ap.add_argument("--xlo", type=float); ap.add_argument("--xhi", type=float)
    ap.add_argument("--delta", type=float, default=130e-6); ap.add_argument("--T", type=float, default=650.0)
    a = ap.parse_args()
    comp = {k: float(v) for k, v in (s.split("=") for s in a.comp.split(","))}
    x, lna, Tj, ex, es = from_act(a.act, a.T)
    print(f"table T = {Tj} C, x {x.min():.4f}-{x.max():.4f}; edges {list(zip(map(str, es), np.round(ex, 4)))}")
    xlo = a.xlo if a.xlo is not None else (ex[ex < a.xb].max() if (ex < a.xb).any() else x.min())
    xhi = a.xhi if a.xhi is not None else (ex[ex > a.xb].min() if (ex > a.xb).any() else x.max())
    r = evaluate(a.xb, xlo, xhi, x, lna, comp, a.T, a.tliq, a.W, a.delta)
    print(f"window used {xlo:.4f}-{xhi:.4f}")
    for k_, v in r.items(): print(f"  {k_:16s} {np.round(v, 4) if isinstance(v, (float, np.ndarray)) else v}")
