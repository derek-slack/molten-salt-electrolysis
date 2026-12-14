"""Stage 1: 3D current distribution in the electrolysis cell (Laplace, primary distribution) -> cell constant,
effective area, and where the current goes (front, back, edges, bottom).

Physics: div(kappa grad phi) = 0 in the melt, kappa uniform. Two identical plate electrodes face each other across
the gap, centred in a cylindrical crucible; anode at +V/2, cathode at -V/2. Melt surface insulating (Neumann).
Crucible wall and bottom either insulating or conducting. A symmetric pair in a symmetric crucible lets us solve a
quarter: the mid-plane between the electrodes is phi = 0 (antisymmetry), the plane through the plate centres is a
mirror (Neumann). A conducting crucible is floating and, by the same antisymmetry, sits at phi = 0 exactly.

Optional (Stage 2 preview): --Rs, a linear surface resistance per electrode (ohm cm2), i.e. eta = Rs i_local, the
measured overpotential per current density split between the two electrodes. Rs = 0 is the primary distribution.

Outputs
  cell constant k = R kappa (1/m): geometry only. Predicted R_Omega = k / kappa (+ R_lead).
  A_eff = gap / k: the area of an ideal parallel-plate cell with the same resistance (counts melt spreading too).
  A_part = (sum i dA)^2 / sum i^2 dA: participation area, the area that carries the current at its rms density.
  current shares on front / back / edges / bottom of each electrode; front and back current-density maps.
  With --kappa and --R-meas: the R_lead implied by each kappa, and the kappa implied with R_lead = 0.

Validation: --box puts the plates across the full cross-section of a closed box (no back, edges or bottom reachable),
where k = gap / (W H) exactly.

numpy/scipy (+ pyamg if installed). Usage (from the repository root; lengths in cm):
  $PY saltdb/electrochem/laplace_cell.py --box --immersion 6 --h 0.25 --out logs/laplace_box
  $PY saltdb/electrochem/laplace_cell.py --name RUN-B --crucible-d 20 --melt-depth 10 --immersion 6 \
      --crucible insulating --kappa 1.1,1.3 --R-meas 40 --h 0.15 --out runs/RUN-B/RUN_B_laplace
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def build(a):
    h = a.h / 100.0
    G2, T, W2, H = a.gap / 200.0, a.thickness / 100.0, a.width / 200.0, a.immersion / 100.0
    if a.box:
        Dm, Rc = H, None
        nx, ny, nz = int(round((G2 + T) / h)), int(round(W2 / h)), int(round(H / h))
    else:
        Dm, Rc = a.melt_depth / 100.0, a.crucible_d / 200.0
        if H >= Dm:
            raise SystemExit("immersion must be less than the melt depth")
        if G2 + T >= Rc or np.hypot(G2 + T, W2) >= Rc:
            raise SystemExit("electrodes do not fit inside the crucible")
        nx = ny = int(np.ceil(Rc / h))
        nz = int(round(Dm / h))
    x = (np.arange(nx) + 0.5) * h
    y = (np.arange(ny) + 0.5) * h
    z = (np.arange(nz) + 0.5) * h          # z = 0 crucible bottom, z = Dm melt surface
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    elec = (X > G2) & (X < G2 + T) & (Y < W2) & (Z > Dm - H)
    inside = np.ones_like(elec) if Rc is None else (X**2 + Y**2 <= Rc**2)
    melt = inside & ~elec
    snapped = dict(gap=2 * h * np.sum(x < G2), thickness=h * np.sum((x > G2) & (x < G2 + T)),
                   width=2 * h * np.sum(y < W2), immersion=h * np.sum(z > Dm - H), melt_depth=h * nz)
    return h, (nx, ny, nz), X, Y, Z, elec, melt, inside, snapped


def solve(a):
    h, (nx, ny, nz), X, Y, Z, elec, melt, inside, snapped = build(a)
    n = int(melt.sum())
    idx = -np.ones(melt.shape, dtype=np.int64)
    idx[melt] = np.arange(n)
    diag = np.zeros(n)
    rhs = np.zeros(n)
    rows, cols, vals = [], [], []
    g_mm = h                                     # kappa h^2 / h
    g_me = h * h / (h / 2 + a.ell)               # half cell of melt + surface resistance, as a length kappa*Rs
    g_wall = 2 * h                               # Dirichlet at a half cell
    faces = {"front": [], "back": [], "edge": [], "bottom": []}
    V_a = 0.5

    for ax in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[ax] = slice(0, -1)
        sl1[ax] = slice(1, None)
        m0, m1 = melt[tuple(sl0)], melt[tuple(sl1)]
        e0, e1 = elec[tuple(sl0)], elec[tuple(sl1)]
        i0, i1 = idx[tuple(sl0)], idx[tuple(sl1)]
        both = m0 & m1
        a0, a1 = i0[both], i1[both]
        rows += [a0, a1]
        cols += [a1, a0]
        vals += [np.full(a0.size, -g_mm)] * 2
        np.add.at(diag, a0, g_mm)
        np.add.at(diag, a1, g_mm)
        # melt below / electrode above along this axis
        for mm, ee, ii, side in ((m0 & e1, None, i0, "lo"), (m1 & e0, None, i1, "hi")):
            k = ii[mm]
            if ax == 0:
                name = "front" if side == "lo" else "back"
            elif ax == 1:
                name = "edge"
            else:
                name = "bottom" if side == "lo" else "top"
            if name == "top" or name not in a.active:
                continue                      # blocked face: insulating (no current)
            np.add.at(diag, k, g_me)
            np.add.at(rhs, k, g_me * V_a)
            faces[name].append(k)
        if not a.box and a.crucible == "conducting":
            # melt next to a cell outside the crucible (staircase wall) -> phi = 0
            out1 = ~inside[tuple(sl1)] & ~elec[tuple(sl1)]
            out0 = ~inside[tuple(sl0)] & ~elec[tuple(sl0)]
            np.add.at(diag, i0[m0 & out1], g_wall)
            np.add.at(diag, i1[m1 & out0], g_wall)

    # mid-plane x = 0: phi = 0
    np.add.at(diag, idx[0][melt[0]], g_wall)
    if not a.box and a.crucible == "conducting":
        np.add.at(diag, idx[-1][melt[-1]], g_wall)            # grid edge in x is outside the cylinder anyway
        np.add.at(diag, idx[:, -1][melt[:, -1]], g_wall)
        np.add.at(diag, idx[:, :, 0][melt[:, :, 0]], g_wall)  # crucible bottom
    rows.append(np.arange(n))
    cols.append(np.arange(n))
    vals.append(diag)
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))

    t0 = time.time()
    try:
        import pyamg
        ml = pyamg.smoothed_aggregation_solver(A, symmetry="symmetric")
        phi = ml.solve(rhs, tol=1e-10, accel="cg", maxiter=200)
        how = "pyamg"
    except ImportError:
        M = sp.diags(1.0 / diag)
        phi, info = spla.cg(A, rhs, M=M, rtol=1e-10, maxiter=20000)
        how = f"cg/jacobi (info {info}; pip install pyamg for speed)"
    t_solve = time.time() - t0

    # current leaving the anode (quarter domain), per face type, and per face cell
    I = {}
    cells = {}
    for name, ks in faces.items():
        k = np.concatenate(ks) if ks else np.zeros(0, dtype=np.int64)
        Ik = g_me * (V_a - phi[k])
        I[name] = 2 * Ik.sum()  # y-mirror doubles the anode; the x half holds the cathode
        cells[name] = (k, Ik)
    I_tot = sum(I.values())
    allI = np.concatenate([cells[nm][1] for nm in cells])
    A_part = 2 * allI.sum() ** 2 / np.sum(allI**2) * h * h
    i_loc = allI / (h * h)
    # surface dissipation: each face cell carries Rs/h^2 = ell/h^2 (kappa = 1); both electrodes and the y-mirror:
    # R_surf = sum(I_j^2) ell/h^2 / (sum I_j)^2, R_total = 1/I_full; R_ohm = R_total - R_surf (melt only)
    R_surf = (np.sum(allI**2) * a.ell / (h * h)) / (allI.sum() ** 2) if a.ell else 0.0
    A_onset = 2 * allI.sum() / i_loc.max()          # I_total / i_peak: area that reaches the limit at the same I
    return dict(h=h, shape=(nx, ny, nz), n=n, I=I, I_tot=I_tot, A_part=A_part, A_onset=A_onset, R_surf=R_surf,
                peak_over_mean=float(i_loc.max() / (2 * allI.sum() / (2 * len(allI) * h * h))), phi=phi, idx=idx, X=X, Y=Y, Z=Z,
                cells=cells, melt=melt, elec=elec, snapped=snapped, how=how, t=t_solve, g_me=g_me)


def _parse_pulses(sp):
    out = []
    for part in str(sp).split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def fit_mode(a, kappas):
    """Fit the boundary (polarization) resistance R_b, equal on both electrodes, so that the solved total current equals
    the measured current at the measured hold voltage less the non-melt resistance:
        G (kappa = 1, 1 V, R_b = 0) -> k = 1/G;  kappa = k / (R_Omega,meas - R_lead)       [--kappa-mode interrupt]
                                          or  kappa given, R_nonmelt = R_Omega,meas - k/kappa  [--kappa-mode given]
        U = V_on - I * R_nonmelt;   solve  kappa * U * I1(ell = kappa R_b) = I_meas  for R_b
    then A_eff = A_front / (front-face share of the current)."""
    import pandas as pd
    from scipy.optimize import brentq
    rleads = [float(v) for v in str(a.R_lead).split(",")]
    if a.timeseries:
        if not a.area_recorded:
            raise SystemExit("--timeseries needs --area-recorded (cm2) to turn i_A_cm2 into amps")
        T = pd.read_csv(a.timeseries)
        if a.pulses:
            T = T[T.pulse.isin(_parse_pulses(a.pulses))]
        cases = [(int(q.pulse), float(q.i_A_cm2) * a.area_recorded, float(q.V_on), float(q.R_ohm)) for q in T.itertuples()]
    else:
        if a.V_cell is None or a.I_meas is None or a.R_meas is None:
            raise SystemExit("fit mode needs --timeseries, or --V-cell, --I-meas and --R-meas")
        cases = [(0, a.I_meas, a.V_cell, a.R_meas * 1e-3)]
    if a.kappa_mode == "given" and not kappas:
        raise SystemExit("--kappa-mode given needs --kappa")
    cache = {}

    def run(ell):
        key = round(float(ell), 12)
        if key not in cache:
            a.ell = float(ell)
            cache[key] = solve(a)
        return cache[key]

    r0 = run(0.0)
    s = r0["snapped"]
    k_geom = 1.0 / r0["I_tot"]
    A_front = s["width"] * s["immersion"]
    gap = s["gap"]
    print(f"{a.name}: grid h {100*r0['h']:.3g} cm, {r0['n']} unknowns, {r0['how']}; snapped " +
          ", ".join(f"{k_} {100*v:.3g}" for k_, v in s.items()))
    print(f"geometric cell constant k = 1/G = {k_geom:.4g} 1/m (kappa = 1, no boundary resistance); front face "
          f"{1e4*A_front:.1f} cm2; primary front share {100*r0['I']['front']/r0['I_tot']:.1f} %")
    rows = []
    for RL in rleads:
        for (p, I, V, Rm) in cases:
            row = dict(R_lead_mOhm=1e3 * RL, pulse=p, I_A=I, V_on=V, R_ohm_meas_mOhm=1e3 * Rm)
            if a.kappa_mode == "interrupt":
                R_melt = Rm - RL
                if R_melt <= 0:
                    rows.append(dict(row, note="R_lead >= measured R_Omega"))
                    continue
                kap = k_geom / R_melt
                R_non = RL
            else:
                kap = kappas[0] * 100.0
                R_melt = k_geom / kap
                R_non = Rm - R_melt
            U = V - I * R_non
            f = lambda ell: kap * U * run(ell)["I_tot"] - I
            if f(0.0) <= 0:
                rows.append(dict(row, kappa_S_cm=kap / 100, R_nonmelt_mOhm=1e3 * R_non,
                                 note="no room for polarization: U <= I R_melt"))
                continue
            hi = 1e-4
            while f(hi) > 0 and hi < 10:
                hi *= 4
            ell = brentq(f, 0.0, hi, xtol=1e-8, rtol=1e-4)
            r = run(ell)
            sh = {nm: v / r["I_tot"] for nm, v in r["I"].items()}
            R_melt_sec = (1.0 / r["I_tot"] - r["R_surf"]) / kap
            rows.append(dict(row, i_rec_A_cm2=(I / a.area_recorded if a.area_recorded else np.nan), kappa_S_cm=kap / 100,
                             R_nonmelt_mOhm=1e3 * R_non, U_V=U, R_b_ohm_cm2=1e4 * ell / kap, Wa=ell / gap,
                             eta_pol_V=U - I * R_melt_sec, R_melt_sec_mOhm=1e3 * R_melt_sec,
                             share_front=sh["front"], share_back=sh["back"], share_edge=sh["edge"],
                             share_bottom=sh["bottom"], A_eff_front_cm2=1e4 * A_front / sh["front"],
                             A_part_cm2=1e4 * r["A_part"], A_onset_cm2=1e4 * r["A_onset"],
                             peak_over_mean=r["peak_over_mean"], i_front_A_cm2=I * sh["front"] / (1e4 * A_front),
                             note=""))
            q = rows[-1]
            print(f"  R_lead {1e3*RL:5.1f} mOhm, pulse {p:2d}: I {I:6.2f} A, kappa {q['kappa_S_cm']:.3f} S/cm, "
                  f"R_b {q['R_b_ohm_cm2']:.3g} ohm cm2 (Wa {q['Wa']:.2f}), front share {100*sh['front']:.1f} %, "
                  f"A_eff {q['A_eff_front_cm2']:.1f} cm2, onset area {q['A_onset_cm2']:.1f} cm2", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(a.out + "_fit.csv", index=False, float_format="%.5g")
    good = D[D.note == ""] if "note" in D else D
    if len(good):
        pd.set_option("display.width", 200)
        cols = ["R_lead_mOhm", "pulse", "I_A", "kappa_S_cm", "R_b_ohm_cm2", "Wa", "share_front", "A_eff_front_cm2",
                "A_part_cm2", "A_onset_cm2", "eta_pol_V"]
        print(good[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        pal = ["#257de0", "#f47230", "#00b894", "#c2468f"]
        for m, (RL, g) in enumerate(good.groupby("R_lead_mOhm")):
            ax[0].plot(g.I_A, g.R_b_ohm_cm2, "o-", color=pal[m % 4], label=f"R_lead {RL:g} mOhm")
            ax[1].plot(g.I_A, g.A_eff_front_cm2, "o-", color=pal[m % 4], label=f"R_lead {RL:g} mOhm")
        ax[0].set_ylabel("R_b per electrode (ohm cm2, true area)")
        ax[1].set_ylabel("A_eff = A_front / front share (cm2)")
        for x_ in ax:
            x_.set_xlabel("measured current (A)")
            x_.grid(True, color="#e6e6e6")
            x_.spines[["top", "right"]].set_visible(False)
        ax[0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"{a.name}: boundary resistance fitted to the measured current ({a.kappa_mode} kappa)",
                     x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(a.out + "_fit.png", dpi=150)
    print(f"wrote {a.out}_fit.csv" + (f", {a.out}_fit.png" if len(good) else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="cell")
    ap.add_argument("--crucible-d", type=float, help="cm, inner diameter")
    ap.add_argument("--melt-depth", type=float, help="cm, melt depth at the centre")
    ap.add_argument("--immersion", type=float, required=True, help="cm, electrode depth below the melt surface")
    ap.add_argument("--gap", type=float, default=5.0, help="cm, face to face")
    ap.add_argument("--width", type=float, default=6.0, help="cm")
    ap.add_argument("--thickness", type=float, default=1.27, help="cm")
    ap.add_argument("--crucible", choices=["insulating", "conducting"], default="insulating")
    ap.add_argument("--h", type=float, default=0.25,
                    help="cm, grid spacing; pick one that divides gap/2 and width/2 (0.25, 0.125) and check convergence")
    ap.add_argument("--Rs", type=float, default=0.0, help="ohm cm2 per electrode, per TRUE area (0 = primary)")
    ap.add_argument("--Rs-rec", type=float, default=0.0,
                    help="ohm cm2 per electrode per RECORDED area (measured eta/i); iterated: Rs = Rs_rec * A_part/A_rec")
    ap.add_argument("--iterate", type=int, default=6)
    ap.add_argument("--kappa", default="", help="S/cm, comma list: kappa for Rs scaling (first) and R comparisons")
    ap.add_argument("--R-meas", type=float, help="mOhm, measured R_Omega to compare")
    ap.add_argument("--area-recorded", type=float, help="cm2, recorded area (default width x immersion)")
    ap.add_argument("--active", default="front,back,edge,bottom",
                    help="faces that conduct; the others are insulating (e.g. 'front' = back, edges, bottom blocked)")
    ap.add_argument("--timeseries", help="fit mode: elt_timeseries.py CSV (pulse, i_A_cm2, V_on, R_ohm per pulse)")
    ap.add_argument("--pulses", help="fit mode: pulses to fit, e.g. 1-5")
    ap.add_argument("--V-cell", type=float, help="fit mode (single case): hold voltage V_on (V)")
    ap.add_argument("--I-meas", type=float, help="fit mode (single case): measured current (A)")
    ap.add_argument("--R-lead", default="0", help="ohm, lead/contact resistance; comma list to sweep (e.g. 0,0.007,0.02)")
    ap.add_argument("--kappa-mode", choices=["interrupt", "given"], default="interrupt",
                    help="interrupt: kappa = k/(R_Omega - R_lead); given: kappa from --kappa, non-melt R left over")
    ap.add_argument("--box", action="store_true", help="validation: plates span a closed box, k = gap/(W H)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not a.box and (a.crucible_d is None or a.melt_depth is None):
        raise SystemExit("--crucible-d and --melt-depth are required (or --box)")
    kappas = [float(s) for s in a.kappa.split(",") if s.strip()]
    a.active = {f.strip() for f in a.active.split(",") if f.strip()}
    if a.Rs and not kappas:
        raise SystemExit("--Rs needs --kappa (the surface resistance only means something relative to kappa)")
    # the solve runs at kappa = 1 S/m; a surface resistance Rs then enters as the length kappa*Rs (m)
    a.ell = kappas[0] * 100.0 * a.Rs * 1e-4 if a.Rs else 0.0
    if a.timeseries or a.V_cell is not None:
        return fit_mode(a, kappas)

    if a.Rs_rec and not kappas:
        raise SystemExit("--Rs-rec needs --kappa")
    if a.Rs_rec:
        a.Rs = a.Rs_rec
        A_rec0 = (a.area_recorded if a.area_recorded else a.width * a.immersion)
        for it in range(a.iterate):
            a.ell = kappas[0] * 100.0 * a.Rs * 1e-4
            r = solve(a)
            new = a.Rs_rec * (1e4 * r["A_part"]) / A_rec0
            print(f"  iteration {it}: Rs {a.Rs:.3f} ohm cm2 -> A_part {1e4*r['A_part']:.1f} cm2 -> Rs {new:.3f}")
            if abs(new - a.Rs) < 0.005 * a.Rs:
                a.Rs = new
                break
            a.Rs = new
        a.ell = kappas[0] * 100.0 * a.Rs * 1e-4
    r = solve(a)
    s = r["snapped"]
    k_cell = 1.0 / r["I_tot"] - r["R_surf"]        # 1/m: melt (ohmic) part only; R_Omega = k / kappa
    gap = s["gap"]
    A_eff = gap / k_cell
    A_rec = (a.area_recorded * 1e-4) if a.area_recorded else s["width"] * s["immersion"]
    print(f"{a.name}: grid h {100*r['h']:.3g} cm, {r['shape']} cells, {r['n']} unknowns, {r['how']}, {r['t']:.1f} s")
    print("snapped geometry (cm): " + ", ".join(f"{k_} {100*v:.3g}" for k_, v in s.items()))
    want = dict(gap=a.gap, thickness=a.thickness, width=a.width, immersion=a.immersion,
                melt_depth=a.melt_depth if not a.box else a.immersion)
    for k_, v in want.items():
        if v and abs(100 * s[k_] - v) > 0.02 * v:
            print(f"  WARNING: {k_} snapped to {100*s[k_]:.3g} cm (asked {v:g}): choose --h dividing it")
    if a.Rs:
        print(f"surface resistance: Rs {a.Rs:.3g} ohm cm2 per electrode at kappa {kappas[0]} S/cm "
              f"-> Wa = kappa Rs / gap = {a.ell/gap:.3g}")
    print(f"cell constant k = {k_cell:.4g} 1/m  (ideal parallel plates on the recorded area: "
          f"{gap/A_rec:.4g} 1/m)")
    if a.box:
        exact = gap / (s["width"] * s["immersion"])
        print(f"validation: exact k = gap/(W H) = {exact:.4g} 1/m -> error {100*(k_cell/exact-1):+.2f} %")
    print(f"A_eff = gap/k = {1e4*A_eff:.1f} cm2 ({A_eff/A_rec:.2f} x recorded {1e4*A_rec:.1f} cm2); "
          f"participation area {1e4*r['A_part']:.1f} cm2 ({r['A_part']/A_rec:.2f} x)")
    print("current share: " + ", ".join(f"{nm} {100*v/r['I_tot']:.1f} %" for nm, v in r["I"].items()))
    print(f"peak/mean local current density {r['peak_over_mean']:.2f}; onset area I/i_peak {1e4*r['A_onset']:.1f} cm2 "
          f"({r['A_onset']/A_rec:.2f} x recorded): average current density at onset = i_lim x {r['A_onset']/A_rec:.2f}")
    rows = []
    for kap in kappas:
        R_pred = k_cell / (kap * 100.0)
        line = f"kappa {kap:.3f} S/cm: R_Omega (melt) = {1e3*R_pred:.1f} mOhm"
        row = dict(kappa_S_cm=kap, R_melt_mOhm=1e3 * R_pred)
        if a.R_meas is not None:
            line += f"; measured {a.R_meas:.1f} -> implied R_lead {a.R_meas - 1e3*R_pred:+.1f} mOhm"
            row["R_lead_implied_mOhm"] = a.R_meas - 1e3 * R_pred
        print("  " + line)
        rows.append(row)
    if a.R_meas is not None:
        print(f"  kappa implied with R_lead = 0: {k_cell/(a.R_meas*1e-3)/100:.3f} S/cm")

    import pandas as pd
    summ = dict(name=a.name, h_cm=100 * r["h"], k_cell_per_m=k_cell, A_eff_cm2=1e4 * A_eff,
                A_part_cm2=1e4 * r["A_part"], A_onset_cm2=1e4 * r["A_onset"],
                peak_over_mean=r["peak_over_mean"], A_rec_cm2=1e4 * A_rec, Rs_ohm_cm2=a.Rs,
                crucible=a.crucible, **{f"share_{nm}": v / r["I_tot"] for nm, v in r["I"].items()},
                **{f"snap_{k_}_cm": 100 * v for k_, v in s.items()})
    pd.DataFrame([summ]).to_csv(a.out + "_summary.csv", index=False, float_format="%.5g")
    if rows:
        pd.DataFrame(rows).to_csv(a.out + "_R.csv", index=False, float_format="%.5g")

    # maps: current density on the front and back faces (full width, mirrored), normalised to the mean front value
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = r["h"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    maps = {}
    for nm in ("front", "back"):
        k, Ik = r["cells"][nm]
        if not len(k):
            continue
        pos = np.zeros((len(k), 3), dtype=int)
        inv = -np.ones(r["n"], dtype=np.int64)
        inv[k] = np.arange(len(k))
        sel = np.isin(r["idx"], k)
        coords = np.argwhere(sel)
        order = inv[r["idx"][sel]]
        pos[order] = coords
        jj, kk = pos[:, 1], pos[:, 2]
        img = np.full((r["shape"][1], r["shape"][2]), np.nan)
        img[jj, kk] = Ik / (h * h)
        maps[nm] = img
    ref = np.nanmean(maps["front"]) if "front" in maps else 1.0
    vmax = np.nanpercentile(maps["front"] / ref, 99) if "front" in maps else 1
    np.savez_compressed(a.out + "_maps.npz", h=h, width=s["width"], immersion=s["immersion"],
                        A_eff_cm2=summ["A_eff_cm2"], A_rec_cm2=summ["A_rec_cm2"],
                        **{nm: maps[nm] / ref for nm in maps},
                        **{f"share_{nm}": v / r["I_tot"] for nm, v in r["I"].items()})
    for n_, nm in enumerate(("front", "back")):
        axm = axs[n_]
        if nm in maps:
            img = maps[nm] / ref
            full = np.concatenate([img[::-1], img], axis=0)  # mirror in y
            valid = ~np.all(np.isnan(full), axis=0)
            full = full[:, valid]
            ext = [-100 * h * img.shape[0], 100 * h * img.shape[0], 100 * h * np.argmax(valid),
                   100 * h * (np.argmax(valid) + valid.sum())]
            im = axm.imshow(full.T, origin="lower", extent=ext, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
            axm.set_xlim(-50 * s["width"] - 1, 50 * s["width"] + 1)
            fig.colorbar(im, ax=axm, label="i / mean front i")
        axm.set_title(f"{nm} face: current density", loc="left")
        axm.set_xlabel("across the plate (cm)")
        axm.set_ylabel("height above crucible bottom (cm)")
    names = [nm for nm in ("front", "back", "edge", "bottom") if r["I"][nm] > 0 or nm == "front"]
    axs[2].barh(names, [100 * r["I"][nm] / r["I_tot"] for nm in names], color="#257de0")
    for j, nm in enumerate(names):
        axs[2].text(100 * r["I"][nm] / r["I_tot"] + 1, j, f"{100*r['I'][nm]/r['I_tot']:.1f} %", va="center")
    axs[2].set_xlim(0, 110)
    axs[2].invert_yaxis()
    axs[2].set_xlabel("share of the current (%)")
    axs[2].set_title("where the current goes", loc="left")
    for x_ in axs[2:]:
        x_.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{a.name}: primary current distribution" + (f", Rs {summ['Rs_ohm_cm2']:.3g} ohm cm2" if a.Rs else "")
                 + f" | k {k_cell:.3g} 1/m, A_eff {1e4*A_eff:.0f} cm2 ({A_eff/A_rec:.2f} x recorded)",
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(a.out + ".png", dpi=150)
    print(f"wrote {a.out}.png, {a.out}_summary.csv" + (f", {a.out}_R.csv" if rows else ""))


if __name__ == "__main__":
    main()