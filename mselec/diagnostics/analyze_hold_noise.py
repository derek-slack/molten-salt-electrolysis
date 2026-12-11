"""Voltage fluctuations during the constant-current holds: is there a block / break-through cycle above i_lim?

Hypothesis (dendrite / salt-crust loop): above the limiting current, tips grow, crust caps them, the current moves to
the open area, which then overloads and crusts in turn, while capped spots redissolve. Under constant current that
should show as voltage events during the hold: sharp rises when area is blocked, drops when a tip breaks through or
crust clears. Predictions: no events below i_lim (pulses 1-5), events just above it, a cycle time that shortens with
current, and quiet again once dendrites reach past the boundary layer.

Per pulse, the hold (constant current, first --skip s dropped) is first checked for instrument noise: the ADC step
(quantum_mV), the raw sd, the current ripple (sd_I_mA) and the sample-to-sample coupling of V to I (corr_dVdI, and
R_hf_ohm, the slope dV/dI). The hold is then averaged in --bin s bins, the current-coupled part R_hf (I - median I) is
removed, it is detrended with a running median (--window s), and:
  sd_hold, sd_rest      fluctuation sd of the hold, and of the late rest as the instrument / bath noise floor
  ratio                 sd_hold / sd_rest (1 = no excess fluctuation)
  up_per_min, down_per_min, jump_mV
                        steps: sample-to-sample changes beyond --k robust sd of the rest's changes, merged within 1 s;
                        rate of rises and drops, median size of a step
  skew_dVdt             skewness of the sample-to-sample changes: > 0 sharp rises / slow falls (blocking events),
                        < 0 sharp drops / slow rises (break-through events)
  tau_ac_s              autocorrelation time of the detrended hold (first lag below 1/e): the typical event duration
  drift_mV_min          slope of the hold voltage (trend)
Figure: detrended hold traces (stacked), and the metrics against current density with the i_lim band.

No JAX, seconds. Usage (from the repository root):
  $JPY saltdb/diagnostics/analyze_hold_noise.py runs/RUN-A/RUN_A_full_interrupts.csv.gz --area 30e-4 \
      --i-lim 0.12,0.18 --out runs/RUN-A/RUN_A_hold_noise
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

INK, INK2, GRID, BAND = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#fbe1d3"
C1, C2, C3 = "#257de0", "#f47230", "#00b894"


def mad_sd(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return 1.4826 * float(np.median(np.abs(v - np.median(v)))) if len(v) else np.nan


def bin_mean(t, V, width):
    """Means of V in consecutive bins of width s."""
    if width <= 0:
        return t, V
    idx = np.floor((t - t[0]) / width).astype(int)
    n = np.bincount(idx)
    keep = n > 0
    return (np.bincount(idx, t)[keep] / n[keep], np.bincount(idx, V)[keep] / n[keep])


def detrend(t, V, window):
    s = pd.Series(V, index=pd.to_timedelta(t - t[0], unit="s"))
    trend = s.rolling(f"{window}s", center=True, min_periods=3).median().values
    return V - trend, trend


def steps(t, dV, thr):
    """Merge consecutive same-sign exceedances (within 1 s) into steps; return (up sizes, down sizes)."""
    up, down, cur, sign, t_last = [], [], 0.0, 0, -1e9
    for tk, d in zip(t[1:], dV):
        s = 1 if d > thr else (-1 if d < -thr else 0)
        if s != 0 and s == sign and tk - t_last <= 1.0:
            cur += d
            t_last = tk
            continue
        if sign:
            (up if sign > 0 else down).append(abs(cur))
        cur, sign, t_last = (d, s, tk) if s else (0.0, 0, t_last)
    if sign:
        (up if sign > 0 else down).append(abs(cur))
    return np.array(up), np.array(down)


def acf_time(x, dt, max_lag_s):
    x = np.asarray(x, float) - np.nanmean(x)
    x = np.nan_to_num(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / ac[0] if ac[0] > 0 else ac
    lag = np.arange(n) * dt
    below = np.where((ac < np.exp(-1)) & (lag <= max_lag_s))[0]
    return float(lag[below[0]]) if len(below) else np.nan


def skew(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    s = v.std()
    return float(np.mean(((v - v.mean()) / s) ** 3)) if s > 0 else np.nan


def pulse_hold(g, area, skip):
    g = g.sort_values("t_rel")
    pre = g[g.t_rel < -0.05]
    I_on = float(g[(g.t_rel > -2) & (g.t_rel < -0.1)].I.abs().median())
    on = (pre.I.abs() > 0.5 * I_on).values
    k = len(on) - 1
    while k > 0 and on[k - 1]:
        k -= 1
    t_start = float(pre.t_rel.values[k])
    complete = k > 0  # the hold began inside the window
    h = pre[(pre.t_rel >= t_start + skip) & (pre.t_rel <= -0.2)]
    post = g[g.t_rel > 0]
    back = post[post.I.abs() > 0.5]
    t_stop = (float(back.t_rel.min()) if len(back) else float(post.t_rel.max())) - 0.2
    r = post[(post.t_rel >= max(0.5 * t_stop, t_stop - 120)) & (post.t_rel <= t_stop)]  # late rest: noise floor
    return dict(i=I_on / area / 1e4, hold_s=-t_start, complete=complete, th=h.t_rel.values, Vh=h.V.values,
                Ih=h.I.abs().values,
                tr=r.t_rel.values, Vr=r.V.values)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="interrupts CSV with the full holds (pulse, status, t_star, t_rel, V, I)")
    ap.add_argument("--area", type=float, required=True, help="m2")
    ap.add_argument("--pulses", help="e.g. 1-14 (default: all)")
    ap.add_argument("--skip", type=float, default=20.0, help="s dropped at the start of each hold (transient)")
    ap.add_argument("--window", type=float, default=20.0, help="running-median window for the trend (s)")
    ap.add_argument("--k", type=float, default=5.0, help="step threshold, in robust sd of the rest's binned changes")
    ap.add_argument("--bin", type=float, default=1.0, help="bin width (s) before the fluctuation metrics: removes the "
                                                           "sample-rate (instrument) noise; 0 = raw samples")
    ap.add_argument("--i-lim", help="lo,hi limiting-current band to shade (A/cm2)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    d = pd.read_csv(a.file)
    ks = sorted(d.pulse.unique())
    if a.pulses:
        keep = []
        for part in a.pulses.split(","):
            lo, _, hi = part.partition("-")
            keep += list(range(int(lo), int(hi or lo) + 1))
        ks = [k for k in ks if k in keep]
    rows, traces = [], {}
    for k in ks:
        w = pulse_hold(d[d.pulse == k], a.area, a.skip)
        th, Vh = w["th"], w["Vh"]
        if len(th) < 50:
            print(f"pulse {k}: hold too short in the file, skipped")
            continue
        dt = float(np.median(np.diff(th)))
        Ih = w["Ih"]
        dVr = np.diff(Vh)
        quantum = float(np.min(np.abs(dVr[dVr != 0]))) if np.any(dVr != 0) else np.nan
        # fast V-I coupling (sample to sample): current ripple x resistance is instrumental, not the electrode
        dI = np.diff(Ih)
        R_hf = float(np.dot(dI, dVr) / np.dot(dI, dI)) if np.dot(dI, dI) > 0 else 0.0
        corr = float(np.corrcoef(dI, dVr)[0, 1]) if np.std(dI) > 0 and np.std(dVr) > 0 else np.nan
        # bin to --bin s (removes sample-rate noise), remove the current-coupled part, detrend
        tb, Vb = bin_mean(th, Vh, a.bin)
        _, Ib = bin_mean(th, Ih, a.bin)
        Vc = Vb - R_hf * (Ib - np.median(Ib))
        xh, trend = detrend(tb, Vc, a.window)
        if len(w["tr"]) > 50:
            trb, Vrb = bin_mean(w["tr"], w["Vr"], a.bin)
            xr, _ = detrend(trb, Vrb, a.window)
            noise_d = mad_sd(np.diff(Vrb))
            noise_d = noise_d if noise_d > 0 else float(np.std(np.diff(Vrb)))
        else:
            xr, noise_d = np.array([np.nan]), np.nan
        if not np.isfinite(noise_d) or noise_d <= 0:
            noise_d = float(np.std(np.diff(xh)))
        up, down = steps(tb, np.diff(Vc), a.k * noise_d)
        minutes = (tb[-1] - tb[0]) / 60
        drift = float(np.polyfit(th, Vh, 1)[0]) * 60 * 1e3
        rows.append(dict(pulse=k, i_A_cm2=w["i"], hold_s=w["hold_s"], dt_s=dt, quantum_mV=1e3 * quantum,
                         sd_raw_mV=1e3 * float(np.std(Vh - np.interp(th, tb, trend))), sd_I_mA=1e3 * float(np.std(Ih)),
                         corr_dVdI=corr, R_hf_ohm=R_hf,
                         sd_hold_mV=1e3 * float(np.nanstd(xh)), sd_rest_mV=1e3 * float(np.nanstd(xr)),
                         ratio=float(np.nanstd(xh) / np.nanstd(xr)) if np.nanstd(xr) > 0 else np.nan,
                         up_per_min=len(up) / minutes, down_per_min=len(down) / minutes,
                         jump_mV=1e3 * float(np.median(np.concatenate([up, down]))) if len(up) + len(down) else np.nan,
                         skew_dVdt=skew(np.diff(Vc)), tau_ac_s=acf_time(xh, a.bin, a.window),
                         drift_mV_min=drift))
        traces[k] = (tb, xh, w["i"])
    S = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(S.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    S.to_csv(a.out + ".csv", index=False, float_format="%.6g")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(15, 8.6))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.5, 1, 1])
    axT = fig.add_subplot(gs[:, 0])
    band = [float(v) for v in a.i_lim.split(",")] if a.i_lim else None
    off, step = 0.0, max(4 * float(S.sd_hold_mV.max()), 20.0)
    for k in ks:
        if k not in traces:
            continue
        th, xh, i = traces[k]
        above = band is not None and i > band[0]
        axT.plot(th, 1e3 * xh + off, lw=0.6, color=C2 if above else C1)
        axT.text(th[0], off + 0.35 * step, f"pulse {k}, {i:.2f} A/cm²", fontsize=7.5, color=INK2, va="bottom")
        off -= step
    axT.set_xlabel("time before interrupt (s)")
    axT.set_ylabel(f"hold voltage minus {a.window:g} s running median (mV, offset per pulse)")
    axT.set_title("Hold-voltage fluctuations (orange: above the lower i_lim)", loc="left", fontsize=10, color=INK)
    axT.set_yticks([])
    panels = [("ratio", "excess fluctuation: sd_hold / sd_rest", False),
              ("events", "steps per minute (rises ▲, drops ▼)", False),
              ("jump_mV", "median step size (mV)", False),
              ("skew_dVdt", "skewness of dV (> 0: sharp rises)", False),
              ("tau_ac_s", "autocorrelation time (s)", False),
              ("drift_mV_min", "hold drift (mV/min)", False)]
    for n, (col, title, logy) in enumerate(panels):
        ax = fig.add_subplot(gs[n // 2, 1 + n % 2])
        i = S.i_A_cm2.values
        if col == "events":
            ax.plot(i, S.up_per_min, "^", color=C2, ms=6, mec="white", label="rises")
            ax.plot(i, S.down_per_min, "v", color=C1, ms=6, mec="white", label="drops")
            ax.legend(fontsize=7.5, frameon=False)
        else:
            ax.plot(i, S[col], "o", color=C1, ms=6, mec="white")
        if col == "ratio":
            ax.axhline(1, color=INK2, lw=0.8, ls=":")
        if col == "skew_dVdt":
            ax.axhline(0, color=INK2, lw=0.8, ls=":")
        for kk, ii, vv in zip(S.pulse, i, S[col] if col != "events" else S.up_per_min):
            if np.isfinite(vv):
                ax.annotate(str(kk), (ii, vv), xytext=(3, 3), textcoords="offset points", fontsize=7, color=INK2)
        if band:
            ax.axvspan(band[0], band[1], color=BAND, lw=0, zorder=0)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        if n >= 4:
            ax.set_xlabel("current density (A/cm²)")
    fig.suptitle("RUN-A: voltage fluctuations during the constant-current holds"
                 + (f"  (shaded: i_lim {band[0]:g}-{band[1]:g} A/cm²)" if band else ""), x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(a.out + ".png", dpi=150)
    print(f"wrote {a.out}.png, {a.out}.csv")


if __name__ == "__main__":
    main()