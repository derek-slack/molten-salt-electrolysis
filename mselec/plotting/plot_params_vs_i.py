"""ELT single-pulse fits against current density, one colour per method, and every relaxation against its fits.

Each method is a set of single-pulse fit_elt_dshape.py CSVs (--pulses k), given as --set "LABEL=GLOB" (repeat, up to
four, in drawing order). What a set contains is read from its CSVs: a fast term if A_fast is non-zero, a
composition-dependent D (FoKL GP) if n_beta > 0 (then the _Dx.csv next to each CSV gives D(x)). --ref "LABEL=CSV"
draws a reference joint fit's D (dashed, in that set's colour).

Figure 1 (<out>_params_vs_i.png), 3 x 3: D at x_b; K_c and K_a = c_T D(x_b) / delta; delta_c and delta_a; rms misfit;
surface compositions x_c, x_a with the liquid window (--table); fast-term amplitude per unit current A_k/i; tau_f;
R_Omega (sqrt-t extrapolation, from the data); the GP sets' D(x)/D(x_b) per pulse, coloured by current.
Shading: --onset lo,hi. Open markers: --phase3 pulses.
Figure 2 (<out>_relaxations.png): every pulse, data and each method's fit, log time; rms per method in the title.

No JAX, seconds. Usage (from the repository root):
  $JPY saltdb/plotting/plot_params_vs_i.py --x-b 0.44 --c-T 3.0e4 --T-C 650 --onset 0.12,0.18 \
      --set "D fixed=$STEM*_650fix_p*.csv" --set "asymmetric, constant D=$STEM*_650asym_p*.csv" \
      --set "fast term=$STEM*_650fast_p*.csv" --set "GP D(x)=$STEM*_650gp_p*.csv" \
      --ref "asymmetric, constant D=$STEM_dshape_n0_asym_650.csv" --ref "fast term=$STEM_dshape_n0_asym_fast_650.csv" \
      --table logs/act_table.npz --out runs/RUN-A/RUN_A_650_methods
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
MARK = ["s", "o", "^", "D"]


def parse_pulses(spec):
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def load(pattern, c_T, x_b):
    rows, curves, dx = [], {}, {}
    for f in sorted(glob.glob(pattern)):
        if f.endswith(("_Dx.csv", "_summary.csv")) or "_params_" in os.path.basename(f):
            continue
        P = pd.read_csv(f)
        if "pulse" not in P:
            continue
        if "holdout" in P:
            P = P[P["holdout"] != True]  # noqa: E712
        if len(P) != 1:
            print(f"  skip {os.path.basename(f)}: {len(P)} fitted pulses (expected a single-pulse fit)")
            continue
        r = P.iloc[0].to_dict()
        k = int(r["pulse"])
        r["D_xb"] = float(r["D_Al0"])
        dxp = f.replace(".csv", "_Dx.csv")
        if int(r.get("n_beta", 0) or 0) > 0 and os.path.exists(dxp):
            X = pd.read_csv(dxp)
            r["D_xb"] = float(np.exp(np.interp(x_b, X["x"], np.log(X["D_Al"]))))
            dx[k] = (X["x"].values, X["D_Al"].values / r["D_xb"])
        rows.append(r)
        cp = f.replace(".csv", "_curves.npz")
        if os.path.exists(cp):
            C = np.load(cp)
            curves[k] = (C[f"p{k}_t"], C[f"p{k}_V"], C[f"p{k}_model"])
    if not rows:
        return None, {}, {}
    T = pd.DataFrame(rows).sort_values("pulse").drop_duplicates("pulse", keep="last").set_index("pulse")
    T["K_c"] = c_T * T["D_xb"] / T["delta_c_m"]
    T["K_a"] = c_T * T["D_xb"] / T["delta_a_m"]
    T["A_fast"] = T["A_fast"] if "A_fast" in T else 0.0
    T["Af_per_i"] = T["A_fast"] / T["i_A_cm2"]
    return T, curves, dx


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, help="'LABEL=GLOB' of single-pulse CSVs (repeat)")
    ap.add_argument("--ref", action="append", default=[], help="'LABEL=CSV' joint fit whose D is drawn for that set")
    ap.add_argument("--x-b", type=float, required=True)
    ap.add_argument("--c-T", type=float, required=True)
    ap.add_argument("--T-C", type=float, required=True, help="for the titles and the window edges")
    ap.add_argument("--onset", help="lo,hi current densities (A/cm2) of the onset band")
    ap.add_argument("--table", help="activity table: its liquid-window edges at --T-C go on the surface panel")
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
        raise SystemExit("no single-pulse fits found")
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
    from matplotlib import cm, colors
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

    # ------------------------------------------------------------------ figure 1: parameters vs current density
    fig, ax = plt.subplots(3, 3, figsize=(15, 11))
    ax = ax.ravel()

    def pts(axx, T, y, color, marker, scale=1.0, open_all=False):
        i = T["i_A_cm2"].values
        v = scale * np.asarray(y, float)
        ok = np.isfinite(v)
        o = np.argsort(i[ok])
        axx.plot(i[ok][o], v[ok][o], color=color, lw=1, alpha=0.5)
        for k, ii, vv in zip(T.index, i, v):
            op = open_all or k in p3
            axx.plot(ii, vv, marker, color=color, ms=6, mfc="white" if op else color, mec=color if op else "white",
                     mew=1.3 if op else 0.8)

    for lab, S in sets.items():
        T, c, m = S["T"], S["col"], S["mk"]
        pts(ax[0], T, T["D_xb"], c, m)
        pts(ax[1], T, T["K_c"], c, m, 1e3)
        pts(ax[1], T, T["K_a"], c, m, 1e3, open_all=True)
        pts(ax[2], T, T["delta_c_m"], c, m, 1e6)
        pts(ax[2], T, T["delta_a_m"], c, m, 1e6, open_all=True)
        pts(ax[3], T, T["rms_mV"], c, m)
        pts(ax[4], T, T["x_c"], c, m)
        pts(ax[4], T, T["x_a"], c, m, open_all=True)
        if np.any(T["A_fast"] != 0):
            pts(ax[5], T, T["Af_per_i"], c, m, 1e3)
            pts(ax[6], T, T["tau_f"], c, m)
        if lab in refs:
            ax[0].axhline(refs[lab], color=c, ls=(0, (4, 2)), lw=1.1)
    T0 = next(iter(sets.values()))["T"]
    pts(ax[7], T0, T0["R_ohm_sqrt"], INK2, "o")
    gp = [(lab, S) for lab, S in sets.items() if S["DX"]]
    imax = float(max(S["T"]["i_A_cm2"].max() for S in sets.values()))
    norm = colors.Normalize(0, imax)
    for lab, S in gp:
        for k, (xs, g) in sorted(S["DX"].items()):
            ax[8].plot(xs, g, color=cm.Blues(0.3 + 0.7 * norm(float(S["T"].loc[k, "i_A_cm2"]))), lw=1.4,
                       ls="-" if k not in p3 else (0, (3, 1.5)))
    if gp:
        ax[8].axhline(1, color=INK2, lw=0.8)
        ax[8].axvline(a.x_b, color=INK2, lw=0.8, ls=":")
        sm = cm.ScalarMappable(norm=norm, cmap=colors.LinearSegmentedColormap.from_list(
            "b", [cm.Blues(0.3), cm.Blues(1.0)]))
        fig.colorbar(sm, ax=ax[8], label="current density (A/cm²)")
    else:
        ax[8].text(0.5, 0.5, "no GP set", ha="center", va="center", transform=ax[8].transAxes, color=INK2)
    if a.table:
        Z = np.load(a.table, allow_pickle=True)
        edges = [float(x) for tc, x in zip(Z["edge_T_C"], Z["edge_x"]) if abs(float(tc) - a.T_C) < 1e-6]
        print(f"\nliquid window at {a.T_C:g} C: {edges}")
        for xe in edges:
            ax[4].axhline(xe, color=INK2, lw=1, ls=(0, (4, 2)))
            if gp:
                ax[8].axvline(xe, color=INK2, lw=1, ls=(0, (4, 2)))

    titles = ["D at x_b (m²/s); dashed: joint fit, pulses 1-5", "K = c_T D/δ (10⁻³ mol m⁻² s⁻¹); filled c, open a",
              "boundary layer δ (µm); filled cathode, open anode", "rms misfit (mV)",
              "surface x(AlF₃); filled cathode, open anode; dashed: liquidus", "fast term A_k / i (mV per A/cm²)",
              "fast term τ_f (s)", "R_Ω (Ω), √t extrapolation (data)", "GP: D(x) / D(x_b) per pulse"]
    for j, axx in enumerate(ax):
        axx.set_title(titles[j], loc="left", fontsize=9, color=INK)
        axx.grid(True, color=GRID, lw=0.5)
        axx.set_axisbelow(True)
        if j == 8:
            axx.set_xlabel("x(AlF₃)")
            continue
        if onset:
            axx.axvspan(onset[0], onset[1], color=ONSET, lw=0, zorder=0)
            axx.axvspan(onset[1], imax + 0.05, color=BEYOND, lw=0, zorder=0)
        axx.set_xlim(0, imax + 0.04)
        if j >= 6:
            axx.set_xlabel("current density (A/cm²)")
    for j in (0, 1, 3, 6):
        ax[j].set_yscale("log")
    h = [plt.Line2D([], [], marker=S["mk"], color=S["col"], ms=6, mec="white", lw=1, label=lab)
         for lab, S in sets.items()]
    h.append(plt.Line2D([], [], marker="o", ls="none", color=INK2, mfc="white", ms=6, label="open: 0.5 A/cm² holds "
                        "(and anode in K, δ, x)"))
    fig.legend(handles=h, loc="upper right", ncol=len(h), frameon=False, fontsize=8.5, bbox_to_anchor=(0.995, 0.975))
    fig.suptitle(f"RUN-A, {a.T_C:g} °C: single-pulse fits by method vs current density"
                 + ("  (shading: onset band, then film / deposit regime)" if onset else ""),
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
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
    fig.suptitle(f"RUN-A, {a.T_C:g} °C: every relaxation against each method's single-pulse fit "
                 f"(rms in legend order)", x=0.01, ha="left", fontsize=10.5, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(a.out + "_relaxations.png", dpi=160)
    print(f"\nwrote {a.out}_params_vs_i.png, {a.out}_relaxations.png, {a.out}_params.csv")


if __name__ == "__main__":
    main()