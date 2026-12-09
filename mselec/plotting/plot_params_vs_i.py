"""ELT fits against current density, one colour per method, and every relaxation against its fits.

Each method is a CSV, or a glob of CSVs, given as --set "LABEL=PATH" (repeat, up to four, in drawing order): a joint
fit (one row per pulse, shared D), single-pulse runs (--pulses k, one row each), or a fit_elt_cathode.py run
(D held from pulse 1, delta per pulse). What a set contains is read from its CSVs: a fast term if A_fast is non-zero, a
composition-dependent D (FoKL GP) if n_beta > 0 (then the _Dx.csv next to each CSV gives D(x)). --ref "LABEL=CSV"
draws a reference joint fit's D (dashed, in that set's colour).

Figure 1 (<out>_params_vs_i.png), 2 x 3, the quantities of "Estimating K and R_Omega at each current interrupt":
K_c and K_a (eq. 3, K = c_T D / delta for a fit); surface compositions x_c, x_a against the liquidus; R_Omega;
eta_tot (sqrt-t intercept, eq. 5) split into eta_c and eta_a; D_Al (sec. 4.3); and each fit's rms misfit.
--procedure adds the note's own algebraic values (elt_timeseries.py: K_1 from pulse 1, K_a = K_1, K_c,j from
eta_tot,j) as a black series. Shading: --onset lo,hi. Open markers: --phase3 pulses.
Figure 2 (<out>_relaxations.png): every pulse, data and each method's fit, log time; rms per method in the title.

No JAX, seconds. Usage with the existing 655 C fits (from the repository root):
  $JPY saltdb/plotting/plot_params_vs_i.py --x-b 0.44 --c-T 3.0e4 --T-C 655 --onset 0.12,0.18 \
      --set "D fixed (pulse 1)=$STEM_both_wide.csv" --set "asymmetric, constant D=$STEM_dshape_n0_asym_tol.csv" \
      --set "fast term=$STEM_dshape_n0_asym_fast_diag.csv" --set "GP D(x)=$STEM_dshape_n3_asym_tol.csv" \
      --procedure "$STEM_timeseries_procedure.csv" \
      --table logs/act_table.npz --out runs/RUN-A/RUN_A_655_methods
(the procedure CSV: python saltdb/electrochem/elt_timeseries.py "$STEM.csv.gz" --table logs/act_table.npz \
      --T-C 655 --x-b 0.44 --t-al 0.02 --area 30e-4 --no-plot)
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
ONSET, BEYOND, WARN = "#fbe1d3", "#e8e8e8", "#b5450b"
PALETTE = ["#257de0", "#f47230", "#00b894", "#c2468f"]  # fixed order (validated, all pairs); 5th refused
MARK = ["o", "^", "D", "P"]  # "s" is the procedure note's series
CATH_ETA, ANOD_ETA = "#257de0", "#f47230"


def parse_pulses(spec):
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def load(pattern, c_T, x_b):
    """Rows from every CSV matching pattern: single-pulse runs (one row each) or a joint fit (one row per pulse,
    shared D). Reads fit_elt_dshape.py CSVs and fit_elt_cathode.py CSVs (D_eff, t_al, K_c, K_a; D held from pulse 1).
    A pulse in several files keeps the last one (sorted file order)."""
    rows, curves, dx = [], {}, {}
    for f in sorted(glob.glob(pattern)):
        if f.endswith(("_Dx.csv", "_summary.csv")) or "_params" in os.path.basename(f):
            continue
        P = pd.read_csv(f)
        if "pulse" not in P:
            continue
        if "holdout" in P:
            P = P[P["holdout"] != True]  # noqa: E712
        if "D_Al0" not in P and {"D_eff", "t_al"} <= set(P):  # fit_elt_cathode.py
            P["D_Al0"] = P["D_eff"] / (1 - P["t_al"])
        P = P[np.isfinite(P.get("delta_c_m", pd.Series(np.nan, index=P.index)).astype(float))]
        if P.empty:
            continue
        P["D_xb"] = P["D_Al0"].astype(float)
        dxp = f.replace(".csv", "_Dx.csv")
        gx = None
        if int(P["n_beta"].iloc[0] if "n_beta" in P else 0) > 0 and os.path.exists(dxp):
            X = pd.read_csv(dxp)
            Db = float(np.exp(np.interp(x_b, X["x"], np.log(X["D_Al"]))))
            P["D_xb"], gx = Db, (X["x"].values, X["D_Al"].values / Db)
        cp = f.replace(".csv", "_curves.npz")
        C = np.load(cp) if os.path.exists(cp) else None
        for _, r in P.iterrows():
            k = int(r["pulse"])
            rows.append(r.to_dict())
            if gx is not None:
                dx[k] = gx
            if C is not None and f"p{k}_t" in C.files:
                curves[k] = (C[f"p{k}_t"], C[f"p{k}_V"], C[f"p{k}_model"])
    if not rows:
        return None, {}, {}
    T = pd.DataFrame(rows).sort_values("pulse").drop_duplicates("pulse", keep="last").set_index("pulse")
    if "delta_a_m" not in T:
        T["delta_a_m"] = T["delta_c_m"]
    T["K_c"] = c_T * T["D_xb"] / T["delta_c_m"]
    T["K_a"] = c_T * T["D_xb"] / T["delta_a_m"]
    T["A_fast"] = T["A_fast"].fillna(0.0) if "A_fast" in T else 0.0
    T["Af_per_i"] = T["A_fast"] / T["i_A_cm2"]
    return T, curves, dx


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, help="'LABEL=PATH' (CSV or glob; repeat)")
    ap.add_argument("--ref", action="append", default=[], help="'LABEL=CSV' joint fit whose D is drawn for that set")
    ap.add_argument("--x-b", type=float, required=True)
    ap.add_argument("--c-T", type=float, required=True)
    ap.add_argument("--T-C", type=float, required=True, help="for the titles and the window edges")
    ap.add_argument("--onset", help="lo,hi current densities (A/cm2) of the onset band")
    ap.add_argument("--table", help="activity table: its liquid-window edges at --T-C go on the surface panel")
    ap.add_argument("--procedure", help="elt_timeseries.py CSV: K_c, K_a, R_Omega, eta_tot, eta_c, eta_a, x_c, x_a per "
                                        "interrupt by the procedure note (algebraic, no transient fit)")
    ap.add_argument("--phase3", default="10-14", help="pulses drawn with open markers (0.5 A/cm2 holds)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if len(a.set) > len(PALETTE):
        raise SystemExit(f"at most {len(PALETTE)} methods per figure")

    sets = {}
    for s in a.set:
        lab, _, pat = s.partition("=")
        T, C, DX = load(pat, a.c_T, a.x_b)
        if T is None:
            print(f"{lab}: no fits match {pat}")
            continue
        n = len(sets)
        sets[lab] = dict(T=T, C=C, DX=DX, col=PALETTE[n], mk=MARK[n])
        print(f"{lab}: pulses {list(T.index)}")
    if not sets:
        raise SystemExit("no fits found")
    refs = {}
    for s in a.ref:
        lab, _, path = s.partition("=")
        J = pd.read_csv(path)
        J = J[J["holdout"] != True] if "holdout" in J else J  # noqa: E712
        refs[lab] = float(J["D_Al0"].iloc[0])
    p3 = set(parse_pulses(a.phase3))
    onset = [float(v) for v in a.onset.split(",")] if a.onset else None

    cols = ["i_A_cm2", "D_xb", "delta_c_m", "delta_a_m", "K_c", "K_a", "x_c", "x_a", "V0", "A_fast", "Af_per_i",
            "tau_f", "rms_mV", "R_ohm_sqrt", "chi2_red", "n_beta"]
    pd.set_option("display.width", 220)
    rows = []
    for lab, S in sets.items():
        T = S["T"][[c for c in cols if c in S["T"]]].copy()
        print(f"\n{lab}:")
        print(T.to_string(float_format=lambda v: f"{v:.4g}"))
        T.insert(0, "method", lab)
        rows.append(T.reset_index())
    pd.concat(rows).to_csv(a.out + "_params.csv", index=False, float_format="%.6g")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

    # ------------------------------------------------------------------ figure 1: the note's quantities vs i
    PR = None
    if a.procedure and not os.path.exists(a.procedure):
        print(f"\n--procedure {a.procedure} not found: run elt_timeseries.py first (see the usage); plotting without it")
    elif a.procedure:
        PR = pd.read_csv(a.procedure).set_index("pulse")
        PR = PR[np.isfinite(PR["i_A_cm2"])]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.4))
    ax = ax.ravel()

    def pts(axx, T, y, color, marker, scale=1.0, open_all=False, line=True):
        i = T["i_A_cm2"].values
        v = scale * np.asarray(y, float)
        ok = np.isfinite(v)
        o = np.argsort(i[ok])
        if line:
            axx.plot(i[ok][o], v[ok][o], color=color, lw=1, alpha=0.5)
        for k, ii, vv in zip(T.index, i, v):
            op = open_all or k in p3
            axx.plot(ii, vv, marker, color=color, ms=6, mfc="white" if op else color, mec=color if op else "white",
                     mew=1.3 if op else 0.8)

    for lab, S in sets.items():
        T, c, m = S["T"], S["col"], S["mk"]
        pts(ax[0], T, T["K_c"], c, m, 1e3)
        pts(ax[0], T, T["K_a"], c, m, 1e3, open_all=True)
        pts(ax[1], T, T["x_c"], c, m)
        pts(ax[1], T, T["x_a"], c, m, open_all=True)
        pts(ax[4], T, T["D_xb"], c, m)
        pts(ax[5], T, T["rms_mV"], c, m)
        if lab in refs:
            ax[4].axhline(refs[lab], color=c, ls=(0, (4, 2)), lw=1.1)
    if PR is not None:  # procedure note 4.4-4.5: algebraic, from eta_tot and K_a = K_1
        pts(ax[0], PR, PR["K_c"], INK, "s", 1e3)
        ax[0].axhline(1e3 * float(PR["K_a"].iloc[0]), color=INK, ls=":", lw=1)
        pts(ax[1], PR, PR["x_c"], INK, "s")
        pts(ax[1], PR, PR["x_a"], INK, "s", open_all=True)
        pts(ax[2], PR, PR["R_ohm"], INK, "s")
        pts(ax[3], PR, PR["eta_tot"], INK, "s", 1e3)
        pts(ax[3], PR, PR["eta_c"].abs(), CATH_ETA, "v", 1e3)
        pts(ax[3], PR, PR["eta_a"], ANOD_ETA, "^", 1e3)
        ax[3].plot([], [], "v", color=CATH_ETA, label="|η_c| (cathode)")
        ax[3].plot([], [], "^", color=ANOD_ETA, label="η_a (anode, K_a = K_1)")
        ax[3].plot([], [], "s", color=INK, label="η_tot (√t intercept)")
        ax[3].legend(fontsize=7.5, frameon=False, loc="upper left")
    else:
        T0 = next(iter(sets.values()))["T"]
        pts(ax[2], T0, T0["R_ohm_sqrt"], INK, "s")
        ax[3].text(0.5, 0.5, "pass --procedure (elt_timeseries.py CSV)", ha="center", va="center",
                   transform=ax[3].transAxes, color=INK2)
    imax = float(max([S["T"]["i_A_cm2"].max() for S in sets.values()]
                     + ([PR["i_A_cm2"].max()] if PR is not None else [])))
    if a.table:
        Z = np.load(a.table, allow_pickle=True)
        edges = [float(x) for tc, x in zip(Z["edge_T_C"], Z["edge_x"]) if abs(float(tc) - a.T_C) < 1e-6]
        print(f"\nliquid window at {a.T_C:g} C: {edges}")
        for xe in edges:
            ax[1].axhline(xe, color=INK2, lw=1, ls=(0, (4, 2)))

    titles = ["K_c (filled), K_a (open), eq. 3  (10⁻³ mol m⁻² s⁻¹)",
              "surface x_c (filled), x_a (open), eq. 3; dashed: liquidus",
              "R_Ω = (V_on − η_tot)/I, §4.1  (Ω)", "overpotential at the interrupt, eqs. 2, 5  (mV)",
              "D_Al at x_b, §4.3  (m²/s); dashed: joint fit", "rms misfit of the relaxation fit (mV)"]
    for j, axx in enumerate(ax):
        axx.set_title(titles[j], loc="left", fontsize=9, color=INK)
        axx.grid(True, color=GRID, lw=0.5)
        axx.set_axisbelow(True)
        if onset:
            axx.axvspan(onset[0], onset[1], color=ONSET, lw=0, zorder=0)
            axx.axvspan(onset[1], imax + 0.05, color=BEYOND, lw=0, zorder=0)
        axx.set_xlim(0, imax + 0.04)
        if j >= 3:
            axx.set_xlabel("current density (A/cm²)")
    for j in (0, 4, 5):
        ax[j].set_yscale("log")
    h = [plt.Line2D([], [], marker=S["mk"], color=S["col"], ms=6, mec="white", lw=1, label=lab)
         for lab, S in sets.items()]
    if PR is not None:
        h.append(plt.Line2D([], [], marker="s", color=INK, ms=6, mec="white", lw=1,
                            label="procedure note §4.4–4.5 (no transient fit)"))
    h.append(plt.Line2D([], [], marker="o", ls="none", color=INK2, mfc="white", ms=6,
                        label="open: 0.5 A/cm² holds, and anode in K, x"))
    fig.legend(handles=h, loc="upper right", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.995, 0.995))
    fig.suptitle(f"RUN-A, {a.T_C:g} °C: K, R_Ω, η and surface compositions per interrupt, by method"
                 + ("\nshading: onset band, then film / deposit regime" if onset else ""),
                 x=0.01, ha="left", fontsize=11, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(a.out + "_params_vs_i.png", dpi=160)

    # ------------------------------------------------------------------ figure 2: every relaxation
    allk = sorted(set().union(*[set(S["C"]) for S in sets.values()]))
    nc = 7
    nr = int(np.ceil(len(allk) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(18, 3.4 * nr), sharex=True, squeeze=False)
    for n, k in enumerate(allk):
        axx = ax.flat[n]
        drawn, rms = False, []
        for lab, S in sets.items():
            if k not in S["C"]:
                continue
            t, V, M = S["C"][k]
            if not drawn:
                axx.plot(t, 1e3 * V, "o", ms=1.8, color=INK2, alpha=0.45, mec="none")
                drawn = True
            axx.plot(t, 1e3 * M, color=S["col"], lw=1.5)
            rms.append(f"{float(S['T'].loc[k, 'rms_mV']):.1f}")
        T = next(S["T"] for S in sets.values() if k in S["T"].index)
        i = float(T.loc[k, "i_A_cm2"])
        reg = ("" if not onset else "below onset" if i < onset[0] else "onset" if i < onset[1] else "film / deposits")
        axx.set_title(f"pulse {k}: {i:.2f} A/cm²  {reg}\nrms " + " / ".join(rms) + " mV", loc="left", fontsize=8,
                      color=INK if not onset or i < onset[0] else WARN)
        axx.set_xscale("log")
        axx.grid(True, color=GRID, lw=0.5)
        axx.set_axisbelow(True)
        if n % nc == 0:
            axx.set_ylabel("voltage after interrupt (mV)")
        if n >= len(allk) - nc:
            axx.set_xlabel("time (s)")
    for axx in list(ax.flat)[len(allk):]:
        axx.axis("off")
    h = [plt.Line2D([], [], marker="o", ls="none", color=INK2, ms=4, label="data (bins)")]
    h += [plt.Line2D([], [], color=S["col"], lw=1.8, label=lab) for lab, S in sets.items()]
    fig.legend(handles=h, loc="upper right", ncol=len(h), frameon=False, fontsize=8.5, bbox_to_anchor=(0.995, 0.995))
    fig.suptitle(f"RUN-A, {a.T_C:g} °C: every relaxation against each method's fit "
                 f"(rms in legend order)", x=0.01, ha="left", fontsize=10.5, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(a.out + "_relaxations.png", dpi=160)
    print(f"\nwrote {a.out}_params_vs_i.png, {a.out}_relaxations.png, {a.out}_params.csv")


if __name__ == "__main__":
    main()