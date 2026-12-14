"""Limiting current from the end of salt dissolution in each rest (area-free, no D or delta).

Physics: above the limit, the excess current (I - I_cap) turns into solid at the electrode (lever rule). In the rest
the surface stays at the liquidus while that solid dissolves, and the dissolution is carried away by the same
boundary layer at the same rate, I_cap (in charge units; the lever factors cancel). When the last solid is gone the
surface leaves the liquidus and the voltage drops faster: a knee. For one electrode, with no salt carried in:

    t_p = (I - I_cap) t_hold / I_cap      ->      I_cap = I t_hold / (t_hold + t_p)

The knee marks the LAST salt to go, i.e. the electrode with the smaller capacity. Salt left over from the previous
pulse (no knee in its rest) makes t_p longer, so the no-carryover value is then an underestimate (flagged).
Series resistance does not matter (no current in the rest).

Knee detection: the rest voltage is smoothed (running median), its slope taken over --win seconds; a knee is the
most negative slope after --t-min that is at least --accel times steeper than the slope --lookback seconds earlier.
Check every knee on the plot.

Usage:  $PY saltdb/electrochem/salt_knee.py runs/RUN-A/RUN_A_full_interrupts.csv.gz --out runs/RUN-A/RUN_A_knee
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def rests_and_holds(d):
    out = []
    for k in sorted(d.pulse.unique()):
        g = d[d.pulse == k].sort_values("t_rel")
        pre = g[g.t_rel < -0.05]
        I_on = float(g[(g.t_rel > -2) & (g.t_rel < -0.1)].I.abs().median())
        on = (pre.I.abs() > 0.5 * I_on).values
        j = len(on) - 1
        while j > 0 and on[j - 1]:
            j -= 1
        h = pre.iloc[j:]
        post = g[g.t_rel > 0]
        back = post[post.I.abs() > 0.5]
        t_end = float(back.t_rel.min()) if len(back) else float(post.t_rel.max())
        r = post[post.t_rel < t_end - 0.5]
        I_mean = float(np.trapezoid(h.I.abs(), h.t_rel) / (h.t_rel.iloc[-1] - h.t_rel.iloc[0]))
        out.append(dict(pulse=int(k), I=I_mean, t_hold=-float(h.t_rel.iloc[0]), complete=bool(j > 0),
                        t=r.t_rel.to_numpy(), V=r.V.to_numpy(), t_rest=t_end))
    return out


def find_knee(t, V, win, t_min, accel, lookback, drop_min=0.15e-3, slope_max=-0.3e-3):
    """Knee = where the decay ACCELERATES: slope(t) much steeper than slope(t - lookback). Ordinary relaxation
    only decelerates, so it never qualifies. Returns (time of the steepest slope in the accelerating stretch,
    that slope)."""
    if len(t) < 50 or t[-1] < t_min + lookback + win:
        return np.nan, np.nan
    tt = np.arange(0, t[-1], 0.5)
    Vs = pd.Series(np.interp(tt, t, V)).rolling(int(2 * win), center=True, min_periods=1).median().to_numpy()
    tg = np.arange(t_min, t[-1] - win / 2, 1.0)
    slope = (np.interp(tg + win / 2, tt, Vs) - np.interp(tg - win / 2, tt, Vs)) / win      # V/s
    prev = np.interp(tg - lookback, tg, slope, left=np.nan)
    drop = slope - prev                                                                   # < 0: accelerating
    ok = (np.isfinite(drop) & (slope < accel * np.minimum(prev, -1e-7)) & (drop < -drop_min)
          & (slope < slope_max))
    if not ok.any():
        return np.nan, float(np.nanmin(drop)) if np.isfinite(drop).any() else np.nan
    k = int(np.argmin(np.where(ok, slope, np.inf)))
    return float(tg[k]), float(slope[k])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("interrupts", help="full interrupt file (pulse, t_rel, V, I)")
    ap.add_argument("--win", type=float, default=10.0, help="s, slope window")
    ap.add_argument("--t-min", type=float, default=15.0, help="s, ignore the early relaxation")
    ap.add_argument("--accel", type=float, default=2.0)
    ap.add_argument("--lookback", type=float, default=30.0, help="s")
    ap.add_argument("--drop-min", type=float, default=0.15, help="mV/s, minimum steepening over --lookback")
    ap.add_argument("--slope-max", type=float, default=-0.3, help="mV/s, a knee must be at least this steep")
    ap.add_argument("--area", type=float, help="cm2, to also print A/cm2 (recorded area)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    segs = rests_and_holds(pd.read_csv(a.interrupts))
    rows, prev_knee = [], True
    for s in segs:
        tk, sl = find_knee(s["t"], s["V"], a.win, a.t_min, a.accel, a.lookback, 1e-3 * a.drop_min,
                           1e-3 * a.slope_max)
        cap = s["I"] * s["t_hold"] / (s["t_hold"] + tk) if np.isfinite(tk) else np.nan
        bound = s["I"] * s["t_hold"] / (s["t_hold"] + s["t_rest"])     # no knee in the rest -> cap below this
        r = dict(pulse=s["pulse"], I_A=s["I"], t_hold_s=s["t_hold"], t_rest_s=s["t_rest"],
                 V_end_mV=1e3 * s["V"][-1] if len(s["V"]) else np.nan, knee_s=tk, knee_slope_mV_s=1e3 * sl,
                 I_cap_A=cap, cap_upper_if_no_knee_A=np.nan if np.isfinite(tk) else bound,
                 carryover_suspected=not prev_knee, hold_complete=s["complete"])
        if a.area:
            r["i_cap_A_cm2"] = cap / a.area
        rows.append(r)
        # salt present at the end of this rest? (no knee and still clearly above the low-current baseline)
        prev_knee = bool(np.isfinite(tk) or (len(s["V"]) and s["V"][-1] < 0.015))
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(R.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\nI_cap = I t_hold/(t_hold + knee): the smaller electrode capacity. carryover_suspected: salt likely left"
          " from the previous pulse, so that I_cap is an underestimate. No knee: the salt outlasted the rest, so"
          " I_cap < cap_upper_if_no_knee_A (if this pulse was above the limit at all).")
    R.to_csv(a.out + ".csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(figsize=(12, 6))
    for s, r in zip(segs, rows):
        ln, = ax.plot(s["t"], 1e3 * s["V"], lw=1.2, label=f"p{s['pulse']} {s['I']:.1f} A")
        if np.isfinite(r["knee_s"]):
            ax.axvline(r["knee_s"], color=ln.get_color(), ls=":", lw=1.5)
            ax.plot(r["knee_s"], 1e3 * np.interp(r["knee_s"], s["t"], s["V"]), "o", color=ln.get_color(), ms=9)
    ax.set_ylim(-60, 200)
    ax.set_xlabel("time after interrupt (s)")
    ax.set_ylabel("cell voltage (mV)")
    ax.set_title("Rests: knee (dot, dotted line) = last salt dissolved")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=9)
    f.tight_layout()
    f.savefig(a.out + ".png", dpi=130)
    print(f"wrote {a.out}.csv, {a.out}.png")


if __name__ == "__main__":
    main()
