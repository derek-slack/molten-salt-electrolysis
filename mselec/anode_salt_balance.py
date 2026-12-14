"""Predicted anode mass change from the recorded current: Al dissolved versus salt left by over-limit holds.

Physics (anode of an Al|melt|Al cell):
  Al dissolves at 3F per mole (100 % efficiency assumed): m_Al = 26.98 * Q_total / (3F).
  Above the anode limit I_lim = i_lim * A, AlF3 is produced faster than transport removes it; the excess precipitates
  as the anode-side solid. During rests (I = 0) the film dissolves at the limiting rate, I_lim, until it is gone; the
  film is tracked pulse by pulse (it cannot go negative), plus --after-s of immersion after the last pulse.
  Solid formed per mole of excess AlF3 (lever rule between the solid, x_s, and the liquid at the edge, x_hi):
      n_solid = (1 - x_hi) / (x_s - x_hi) salt-moles, mass = n_solid * M_salt (KAl4F13: x_s 0.8, 78.80 g per salt-mole)
  Predicted change = -m_Al + m_salt (+ frozen-bath drag-out, not modelled: give a range when comparing).

Reads the interrupt file (pulse, t_rel, I; holds before t = 0, rests after). Sweeps --i-lim values.

Usage:
  $PY saltdb/diagnostics/anode_salt_balance.py "$F8" --area 50e-4 --x-hi 0.45 --i-lim 0.25,0.30,0.35,0.40,0.45 \
      --measured 12 --after-s 0
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

F = 96485.33
M_AL = 26.98


def segments(d):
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
        t_rest = float(back.t_rel.min()) if len(back) else float(post.t_rel.max())
        out.append(dict(pulse=k, t=h.t_rel.to_numpy(), I=h.I.abs().to_numpy(), t_hold=-float(h.t_rel.iloc[0]),
                        t_rest=t_rest, complete=j > 0))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("interrupts")
    ap.add_argument("--area", type=float, required=True, help="m2, the area i_lim refers to")
    ap.add_argument("--i-lim", default="0.25", help="A/cm2, comma list")
    ap.add_argument("--x-hi", type=float, required=True, help="AlF3 fraction of the liquid at the anode edge")
    ap.add_argument("--x-s", type=float, default=0.8, help="AlF3 fraction of the anode-side solid (KAl4F13: 0.8)")
    ap.add_argument("--M-salt", type=float, default=78.80, help="g per salt-mole of the solid (KAl4F13: 78.80)")
    ap.add_argument("--after-s", type=float, default=0.0, help="s in the melt at zero current after the last pulse")
    ap.add_argument("--measured", type=float, help="g, measured anode mass change")
    a = ap.parse_args(argv)
    segs = segments(pd.read_csv(a.interrupts))
    Q_tot = sum(float(np.trapezoid(s["I"], s["t"])) for s in segs)
    m_al = M_AL * Q_tot / (3 * F)
    g_per_mol = (1 - a.x_hi) / (a.x_s - a.x_hi) * a.M_salt
    print(f"{len(segs)} pulses, total charge {Q_tot:.0f} C (holds as recorded"
          + ("" if all(s['complete'] for s in segs) else "; some holds start before the file: lower bound") + ")")
    print(f"Al dissolved (100 % efficiency): {m_al:.1f} g; solid per mol excess AlF3: {g_per_mol:.1f} g "
          f"(x_hi {a.x_hi}, x_s {a.x_s})")
    rows = []
    for il in [float(v) for v in a.i_lim.split(",")]:
        Il = il * a.area * 1e4
        film = 0.0
        hist = []
        for s in segs:
            exc = float(np.trapezoid(np.clip(s["I"] - Il, 0, None), s["t"]))
            film += exc
            film = max(0.0, film - Il * s["t_rest"]) if s is not segs[-1] else max(0.0, film - Il * (s["t_rest"] + a.after_s))
            hist.append(film)
        m_salt = film / (3 * F) * g_per_mol
        rows.append(dict(i_lim=il, I_lim_A=Il, film_C=film, salt_g=m_salt, dm_pred_g=m_salt - m_al,
                         peak_film_salt_g=max(hist) / (3 * F) * g_per_mol))
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print(R.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    if a.measured is not None:
        need = a.measured + m_al
        print(f"\nmeasured change {a.measured:+.1f} g -> added material {need:.1f} g (salt + frozen-bath drag-out); "
              f"salt-only bound: i_lim where salt_g = {need:.1f} g")
        ok = R.sort_values("salt_g")
        if ok.salt_g.min() <= need <= ok.salt_g.max():
            print(f"  -> i_lim about {np.interp(need, ok.salt_g, ok.i_lim):.3f} A/cm2 if all added material is salt")


if __name__ == "__main__":
    main()
