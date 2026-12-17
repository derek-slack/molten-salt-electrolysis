"""Compare fit_elt_dshape.py fits: relaxation data against each model, residuals, D(x), and RMS per pulse.

Each --fit is LABEL=path/to/<stem>_dshape_....csv; its _curves.npz and _Dx.csv are read from beside it. Up to three
fits (fixed colour order: blue, orange, aqua). A held-out pulse (from a --holdout run) is drawn dashed: its model
curve is a prediction with D(Phi) from the other pulses.

Usage (from the repository root):
  S="runs/RUN-A/run_a_interrupts"
  python mselec/plotting/plot_dshape_fits.py \
      --fit "symmetric, constant D=${S}_dshape_n0_tol.csv" \
      --fit "asymmetric, constant D=${S}_dshape_n0_asym_tol.csv" \
      --fit "asymmetric, D(x)=${S}_dshape_n3_asym_tol.csv" \
      --table logs/act_table.npz --T-C 655 --x-b 0.44 --out "${S}_dshape_fits.png"
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, fixed order
INK, INK2, GRID, DATA = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#9c9c9c"


def load(spec):
    label, path = spec.split("=", 1)
    P = pd.read_csv(path)
    C = np.load(path.replace(".csv", "_curves.npz"))
    Dx = pd.read_csv(path.replace(".csv", "_Dx.csv"))
    return dict(label=label, P=P, C=C, Dx=Dx)


def style(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", action="append", required=True, help="LABEL=fit CSV (repeat, up to 3)")
    ap.add_argument("--table", help="activity table with liquid-window edges (to mark them on the D(x) panel)")
    ap.add_argument("--T-C", type=float)
    ap.add_argument("--x-b", type=float, default=0.44)
    ap.add_argument("--out", default="dshape_fits.png")
    a = ap.parse_args(argv)
    if len(a.fit) > 3:
        ap.error("at most three fits (beyond that, use small multiples)")
    fits = [load(s) for s in a.fit]

    pulses = sorted({int(k[1:].split("_")[0]) for f in fits for k in f["C"].files if k.endswith("_t")})
    edges = {}
    if a.table and a.T_C is not None:
        Z = np.load(a.table, allow_pickle=True)
        if "edge_T_C" in Z.files:
            edges = {str(s): float(x) for tc, s, x in zip(Z["edge_T_C"], Z["edge_side"], Z["edge_x"])
                     if abs(float(tc) - a.T_C) < 1e-6}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(pulses)
    fig = plt.figure(figsize=(3.2 * n, 10.5), constrained_layout=True)
    gs = fig.add_gridspec(3, n, height_ratios=[1.25, 0.8, 1.15])
    top = [fig.add_subplot(gs[0, j]) for j in range(n)]
    mid = [fig.add_subplot(gs[1, j], sharex=top[j]) for j in range(n)]

    for j, k in enumerate(pulses):
        ax, axr = top[j], mid[j]
        drawn = False
        for c, f in zip(SERIES, fits):
            C = f["C"]
            if f"p{k}_t" not in C.files:
                continue
            t, V, M = C[f"p{k}_t"], C[f"p{k}_V"], C[f"p{k}_model"]
            if not drawn:  # data once (identical across fits)
                ax.plot(t, 1e3 * V, "o", ms=2.5, mfc=DATA, mec="none", label="data")
                drawn = True
            ho = f"p{k}_holdout" in C.files
            ls = (0, (4, 2)) if ho else "-"
            rms = 1e3 * np.sqrt(np.mean((M - V) ** 2))
            ax.plot(t, 1e3 * M, color=c, lw=2, ls=ls, label=f["label"] + (" (predicted)" if ho else ""))
            axr.plot(t, 1e3 * (M - V), color=c, lw=1.6, ls=ls)
            axr.text(0.98, 0.04 + 0.11 * fits.index(f), f"{rms:.2f} mV", transform=axr.transAxes, ha="right",
                     va="bottom", fontsize=8, color=INK2)
        info = next((f["C"][f"p{k}_info"] for f in fits if f"p{k}_info" in f["C"].files), None)
        i_lbl = f"{info[0]:.3f} A/cm²" if info is not None else ""
        ax.set_xscale("log")
        axr.axhline(0, color=INK2, lw=1)
        style(ax, title=f"pulse {k}  ·  {i_lbl}", ylabel="V (mV)" if j == 0 else None)
        style(axr, xlabel="time after interrupt (s)", ylabel="model − data (mV)" if j == 0 else None)
    top[0].legend(fontsize=7.5, frameon=False, loc="upper right")

    # D(x) relative to D(x_b), with the 68% band
    axd = fig.add_subplot(gs[2, : max(2, n // 2)])
    for c, f in zip(SERIES, fits):
        Dx = f["Dx"]
        x, D, s = Dx["x"].values, Dx["D_Al"].values, Dx["logD_sd"].values
        Db = np.exp(np.interp(a.x_b, x, np.log(D)))
        axd.plot(x, D / Db, color=c, lw=2, label=f["label"])
        axd.fill_between(x, D * np.exp(-s) / Db, D * np.exp(s) / Db, color=c, alpha=0.15, lw=0)
        P = f["P"]
        P = P[P["holdout"] != True] if "holdout" in P else P  # noqa: E712
        if "x_c" in P:  # composition range the fitted surfaces reach
            yb = 0.02 + 0.03 * fits.index(f)
            axd.plot([P["x_c"].min(), P["x_a"].max()], [yb] * 2, color=c, lw=4, solid_capstyle="butt",
                     transform=axd.get_xaxis_transform(), clip_on=False)
    for side, xe in edges.items():
        axd.axvline(xe, color=INK2, lw=1, ls=(0, (2, 2)))
        axd.text(xe, 0.97, f" liquidus ({'cathode' if side == 'low' else 'anode'} side)", rotation=90, va="top",
                 ha="right" if side == "low" else "left", fontsize=7.5, color=INK2,
                 transform=axd.get_xaxis_transform())
    axd.axvline(a.x_b, color=INK2, lw=1)
    axd.text(a.x_b, 0.97, " bulk", rotation=90, va="top", fontsize=7.5, color=INK2,
             transform=axd.get_xaxis_transform())
    axd.set_yscale("log")
    style(axd, title="D(x) / D(x_b)  ·  band = 68%; bar at the bottom = surface compositions reached",
          xlabel="x", ylabel="relative diffusivity")
    axd.legend(fontsize=8, frameon=False, loc="lower left")

    # RMS per pulse
    axb = fig.add_subplot(gs[2, max(2, n // 2):])
    wbar = 0.8 / len(fits)
    for q, (c, f) in enumerate(zip(SERIES, fits)):
        P = f["P"].set_index("pulse")
        ys = [float(P.loc[k, "rms_mV"]) if k in P.index else np.nan for k in pulses]
        xs_ = np.arange(n) + (q - (len(fits) - 1) / 2) * wbar
        axb.bar(xs_, ys, width=wbar * 0.92, color=c, label=f["label"])
    axb.set_xticks(np.arange(n), [str(k) for k in pulses])
    style(axb, title="RMS misfit per pulse", xlabel="pulse", ylabel="mV")
    axb.legend(fontsize=8, frameon=False)

    fig.savefig(a.out, dpi=150)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()