"""ELT per-pulse fits against current density, and every relaxation against its fit.

Input: one fit_elt_dshape.py CSV per pulse (single-pulse runs, --pulses k), from up to two passes:
  --fixed GLOB   D_Al,0 held at the joint-fit value (--fix-D): delta_c, delta_a, V0, fast term (A_k, tau_f) per pulse
  --free  GLOB   D_Al,0 also fitted per pulse (D is identified by amplitude + relaxation time; weaker, noisier)
and optionally --joint CSV, the reference joint fit (pulses 1-5, --fast shared) whose D and R_f are drawn as lines.

Figure 1 (<out>_params_vs_i.png): D_Al,0; K_c and K_a = c_T D / delta; delta_c and delta_a; rms misfit;
fast-term amplitude per unit current A_k / i (mV per A/cm2); tau_f; R_Omega (sqrt-t extrapolation); surface
compositions x_c, x_a from the fitted layers. Shading: --onset lo,hi (model valid below lo, onset between, film /
deposits above hi). Open markers: --phase3 pulses (the 0.5 A/cm2 holds).
Figure 2 (<out>_relaxations.png): every pulse, data (bins) and both fits, log time.

No JAX, seconds. Usage (from the repository root):
  $JPY saltdb/plotting/plot_params_vs_i.py --fixed "$STEM*_650fix_p*.csv" --free "$STEM*_650free_p*.csv" \
      --joint "$STEM_dshape_n0_asym_fast_650.csv" --c-T 3.0e4 --T-C 650 --onset 0.12,0.18 \
      --table logs/act_table.npz --out runs/RUN-A/RUN_A_650
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
ONSET, BEYOND, WARN = "#fbe1d3", "#e8e8e8", "#b5450b"
COL = {"fixed": "#257de0", "free": "#00b894"}
LAB = {"fixed": "D fixed (joint fit)", "free": "D free per pulse"}


def parse_pulses(spec):
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def load(pattern, c_T):
    rows, curves = [], {}
    for f in sorted(glob.glob(pattern)):
        if f.endswith(("_Dx.csv", "_summary.csv")):
            continue
        P = pd.read_csv(f)
        if "holdout" in P:
            P = P[P["holdout"] != True]  # noqa: E712
        if len(P) != 1:
            print(f"skip {f}: {len(P)} fitted pulses (expected a single-pulse fit)")
            continue
        r = P.iloc[0].to_dict()
        r["file"] = f
        rows.append(r)
        cp = f.replace(".csv", "_curves.npz")
        if os.path.exists(cp):
            C = np.load(cp)
            k = int(r["pulse"])
            curves[k] = (C[f"p{k}_t"], C[f"p{k}_V"], C[f"p{k}_model"])
    if not rows:
        return None, {}
    T = pd.DataFrame(rows).sort_values("pulse").drop_duplicates("pulse", keep="last").set_index("pulse")
    T["K_c"] = c_T * T["D_Al0"] / T["delta_c_m"]
    T["K_a"] = c_T * T["D_Al0"] / T["delta_a_m"]
    T["Af_per_i"] = T["A_fast"] / T["i_A_cm2"] if "A_fast" in T else np.nan
    return T, curves


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixed", help="glob of the D-fixed single-pulse CSVs")
    ap.add_argument("--free", help="glob of the D-free single-pulse CSVs")
    ap.add_argument("--joint", help="reference joint-fit CSV (D, R_f, tau_f drawn as lines)")
    ap.add_argument("--c-T", type=float, required=True)
    ap.add_argument("--T-C", type=float, required=True, help="for the titles")
    ap.add_argument("--onset", help="lo,hi current densities (A/cm2) of the onset band")
    ap.add_argument("--table", help="activity table: its liquid-window edges at --T-C go on the surface panel")
    ap.add_argument("--phase3", default="10-14", help="pulses drawn with open markers (0.5 A/cm2 holds)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    sets = {}
    for name in ("fixed", "free"):
        pat = getattr(a, name)
        if pat:
            T, C = load(pat, a.c_T)
            if T is not None:
                sets[name] = (T, C)
                print(f"{name}: pulses {list(T.index)}")
    if not sets:
        raise SystemExit("no single-pulse fits found")
    J = None
    if a.joint:
        J = pd.read_csv(a.joint)
        J = J[J["holdout"] != True] if "holdout" in J else J  # noqa: E712
    p3 = set(parse_pulses(a.phase3))
    onset = [float(v) for v in a.onset.split(",")] if a.onset else None

    cols = ["i_A_cm2", "D_Al0", "delta_c_m", "delta_a_m", "K_c", "K_a", "x_c", "x_a", "V0", "A_fast", "Af_per_i",
            "tau_f", "rms_mV", "R_ohm_sqrt", "chi2_red"]
    pd.set_option("display.width", 220)
    for name, (T, _) in sets.items():
        print(f"\n{name}:")
        print(T[[c for c in cols if c in T]].to_string(float_format=lambda v: f"{v:.4g}"))
        T[[c for c in cols if c in T]].to_csv(f"{a.out}_params_{name}.csv", float_format="%.6g")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

    # ------------------------------------------------------------------ figure 1: parameters vs current density
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.6))
    ax = ax.ravel()

    def pts(axx, T, y, color, marker="o", label=None, scale=1.0):
        i = T["i_A_cm2"].values
        v = scale * np.asarray(y, float)
        o = np.argsort(i)
        axx.plot(i[o], v[o], color=color, lw=1, alpha=0.55)
        for k, ii, vv in zip(T.index, i, v):
            op = k in p3
            axx.plot(ii, vv, marker, color=color, ms=6.5, mfc="white" if op else color, mec=color if op else "white",
                     mew=1.4 if op else 1.0)
        if label:
            axx.plot([], [], marker, color=color, ms=6.5, mec="white", label=label)

    for name, (T, _) in sets.items():
        c = COL[name]
        if name == "free":
            pts(ax[0], T, T["D_Al0"], c, label=LAB[name])
        pts(ax[1], T, T["K_c"], c, "o", f"{LAB[name]}: K_c", 1e3)
        pts(ax[1], T, T["K_a"], c, "D", f"{LAB[name]}: K_a", 1e3)
        pts(ax[2], T, T["delta_c_m"], c, "o", f"{LAB[name]}: δ_c", 1e6)
        pts(ax[2], T, T["delta_a_m"], c, "D", f"{LAB[name]}: δ_a", 1e6)
        pts(ax[3], T, T["rms_mV"], c, label=LAB[name])
        if "A_fast" in T:
            pts(ax[4], T, T["Af_per_i"], c, label=LAB[name], scale=1e3)
            pts(ax[5], T, T["tau_f"], c, label=LAB[name])
        pts(ax[7], T, T["x_c"], c, "o", f"{LAB[name]}: x_c")
        pts(ax[7], T, T["x_a"], c, "D", f"{LAB[name]}: x_a")
    T0 = next(iter(sets.values()))[0]
    pts(ax[6], T0, T0["R_ohm_sqrt"], INK2, label="R_Ω (√t extrapolation)")
    if J is not None:
        D_j = float(J["D_Al0"].iloc[0])
        ax[0].axhline(D_j, color=COL["fixed"], ls=(0, (4, 2)), lw=1.2, label=f"joint fit, pulses 1-5: {D_j:.3g}")
        K_j = a.c_T * D_j / J["delta_c_m"].mean()
        ax[1].axhline(1e3 * K_j, color=INK2, ls=":", lw=1, label="joint fit K_c")
        if "R_f_V_per_Acm2" in J and np.isfinite(J["R_f_V_per_Acm2"].iloc[0]):
            ax[4].axhline(1e3 * float(J["R_f_V_per_Acm2"].iloc[0]), color=INK2, ls=":", lw=1, label="joint fit R_f")
        if "tau_f" in J:
            ax[5].axhline(float(J["tau_f"].iloc[0]), color=INK2, ls=":", lw=1, label="joint fit τ_f")
    if a.table:
        Z = np.load(a.table, allow_pickle=True)
        edges = [float(x) for tc, x in zip(Z["edge_T_C"], Z["edge_x"]) if abs(float(tc) - a.T_C) < 1e-6]
        print(f"liquid window at {a.T_C:g} C: {edges}")
        for xe in edges:
            ax[7].axhline(xe, color=INK2, lw=1, ls=(0, (4, 2)))
        ax[7].plot([], [], color=INK2, lw=1, ls=(0, (4, 2)), label=f"liquid window, {a.T_C:g} °C")
    titles = ["D_Al,0 (m²/s)", "K = c_T D/δ (10⁻³ mol m⁻² s⁻¹)", "boundary layer δ (µm)", "rms misfit (mV)",
              "fast term A_k / i (mV per A/cm²)", "fast term τ_f (s)", "R_Ω (Ω)", "surface x(AlF₃), steady layers"]
    for j, axx in enumerate(ax):
        if onset:
            axx.axvspan(onset[0], onset[1], color=ONSET, lw=0, zorder=0)
            axx.axvspan(onset[1], 0.6, color=BEYOND, lw=0, zorder=0)
        axx.set_xlim(0, max(0.55, float(T0["i_A_cm2"].max()) + 0.03))
        axx.grid(True, color=GRID, lw=0.5)
        axx.set_axisbelow(True)
        axx.set_title(titles[j], loc="left", fontsize=9, color=INK)
        if j >= 4:
            axx.set_xlabel("current density (A/cm²)")
        if axx.get_legend_handles_labels()[0]:
            axx.legend(fontsize=7, frameon=False)
    for j in (0, 1, 3, 5):
        ax[j].set_yscale("log")
    if onset:
        ax[0].text(onset[0] / 2, 1.0, "model valid", transform=ax[0].get_xaxis_transform(), ha="center", va="bottom",
                   fontsize=7.5, color=INK2)
    fig.suptitle(f"RUN-A, {a.T_C:g} °C: single-pulse fits (asymmetric layers + fast term) vs current density.  "
                 f"Open markers: 0.5 A/cm² holds; shading: onset band and film/deposit regime",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(a.out + "_params_vs_i.png", dpi=160)

    # ------------------------------------------------------------------ figure 2: every relaxation
    allk = sorted(set().union(*[set(C) for _, C in sets.values()]))
    nc = 7
    nr = int(np.ceil(len(allk) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(17, 3.2 * nr), sharex=True, squeeze=False)
    for n, k in enumerate(allk):
        axx = ax.flat[n]
        drawn = False
        for name, (T, C) in sets.items():
            if k not in C:
                continue
            t, V, M = C[k]
            if not drawn:
                axx.plot(t, 1e3 * V, "o", ms=1.8, color=INK2, alpha=0.5, mec="none")
                drawn = True
            axx.plot(t, 1e3 * M, color=COL[name], lw=1.6)
        T = next(T for T, C in sets.values() if k in C)
        i = float(T.loc[k, "i_A_cm2"])
        reg = ("" if not onset else "below onset" if i < onset[0] else "onset" if i < onset[1] else "film / deposits")
        rms = "; ".join(f"{float(T_.loc[k, 'rms_mV']):.1f}" for T_, C_ in sets.values() if k in T_.index)
        axx.set_title(f"pulse {k}: {i:.2f} A/cm²  ({reg})\nrms {rms} mV", loc="left", fontsize=8.5,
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
    h += [plt.Line2D([], [], color=COL[n_], lw=1.8, label=LAB[n_]) for n_ in sets]
    fig.legend(handles=h, loc="upper right", ncol=len(h), frameon=False, fontsize=8.5, bbox_to_anchor=(0.99, 0.995))
    fig.suptitle(f"RUN-A, {a.T_C:g} °C: every relaxation against its single-pulse fit (asymmetric layers + fast term; "
                 f"rms listed as {' ; '.join(LAB[n_] for n_ in sets)})", x=0.01, ha="left", fontsize=10.5, color=INK,
                 y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(a.out + "_relaxations.png", dpi=160)
    print(f"\nwrote {a.out}_params_vs_i.png, {a.out}_relaxations.png, {a.out}_params_*.csv")


if __name__ == "__main__":
    main()
