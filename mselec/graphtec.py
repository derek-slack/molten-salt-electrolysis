"""Loader for Graphtec GL260 logger exports (current, voltage, salt temperature).

Reads one or more GL260 CSV files, merges them on their absolute timestamps, detects the current pulses and their
interrupts, classifies each interrupt, and builds a Run for the inverse procedure from the usable ones.

Every decision is recorded on the Pulse it applies to (status, reasons, t* uncertainty), so nothing is excluded
silently. Classification (defaults in brackets):
  ok                  usable
  short_on            on period shorter than min_on_s [30 s]: not a steady-state pulse
  short_off           off period shorter than min_off_s [2 s] before the next pulse or end of record
  bad_samples         missing readings ('-------') or |I| > max_abs_current_A [100 A] within the pulse or its off
                      period (+ bad_margin_s [5 s]): logger overrange or leads disconnected
  unsteady_current    the current over the last steady_s [2 s] varies by more than current_tol [5%] of its mean
  reversed_polarity   the ohmic jump at the interrupt has the opposite sign to the current (sensor or lead polarity)
  negative_current    current and jump agree but are negative (electrodes swapped); the procedure expects I > 0

The interrupt time t* is not resolved at 200 ms sampling: it lies between the last on-sample and the first off-sample.
t_star_rule chooses 'midpoint' [default], 'last_on' or 'first_off'; the half-interval is recorded as t_star_unc_s.
How t* should be set is a method decision; the rule only makes the choice explicit.

CLI:
  python graphtec.py FILE [FILE ...] [--area M2 --x-b X --out DIR]
Prints the interrupt table; with --area, --x-b and --out writes run.csv and run_meta.json in the io.load_run format.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):  # run as a script
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from saltdb.electrochem.runs import InterruptCycle, Run  # noqa: E402
else:
    from .runs import InterruptCycle, Run


# ---------------------------------------------------------------------------------------------------- parsing
@dataclass
class GraphtecRecord:
    t: np.ndarray  # s from the first sample of the first file
    I: np.ndarray  # A; NaN where the logger wrote '-------'
    V: np.ndarray  # V
    T_C: np.ndarray  # salt temperature, C
    start: datetime
    files: List[str]
    sampling_s: float
    channels: Dict[str, str]  # 'current' / 'voltage' / 'temperature' -> logger channel id
    n_missing: Dict[str, int]
    file_bounds: List[Tuple[float, float]]  # (t_first, t_last) per file, in record time


def _num(s: str) -> float:
    s = s.strip().strip('"')
    try:
        return float(s)
    except ValueError:
        return float("nan")  # '-------' (overrange or missing) and anything else non-numeric


def _parse_file(path: str):
    lines = open(path, encoding="latin-1").read().splitlines()
    header: Dict[str, List[str]] = {}
    i_units = None
    for k, line in enumerate(lines):
        if line.startswith("NO.,Time"):
            i_units = k
            break
        parts = [p.strip().strip('"') for p in line.split(",")]
        if parts and parts[0] and parts[0] not in header:
            header[parts[0]] = parts[1:]
    if i_units is None or i_units < 1:
        raise ValueError(f"{path}: not a GL260 export (no 'NO.,Time' row)")
    ids = [p.strip().strip('"') for p in lines[i_units - 1].split(",")]  # Number,Date&Time,ms,CH1,CH2,CH3,...

    # map signal names (from the AMP settings rows) to columns
    names = {key: vals[0].lower() for key, vals in header.items()
             if key.startswith("CH") and key[2:].isdigit() and vals}
    col: Dict[str, int] = {}
    for ch, name in names.items():
        if ch not in ids:
            continue
        for role, word in (("current", "current"), ("voltage", "voltage"), ("temperature", "temp")):
            if word in name and role not in col:
                col[role] = ids.index(ch)
    missing_roles = {"current", "voltage", "temperature"} - set(col)
    if missing_roles:
        raise ValueError(f"{path}: could not find channels for {sorted(missing_roles)} (signal names {names})")

    samp = header.get("Sampling interval", ["?"])[0].lower().replace(" ", "")
    if samp.endswith("ms"):
        sampling = float(samp[:-2]) / 1000.0
    elif samp.endswith("s"):
        sampling = float(samp[:-1])
    else:
        raise ValueError(f"{path}: unreadable sampling interval {samp!r}")

    ts, I, V, T = [], [], [], []
    for line in lines[i_units + 1:]:
        if not line.strip():
            continue
        f = line.split(",")
        stamp = datetime.strptime(f[1].strip(), "%Y/%m/%d %H:%M:%S") + timedelta(milliseconds=float(f[2]))
        ts.append(stamp)
        I.append(_num(f[col["current"]]))
        V.append(_num(f[col["voltage"]]))
        T.append(_num(f[col["temperature"]]))
    chans = {role: ids[c] for role, c in col.items()}
    return ts, np.array(I), np.array(V), np.array(T), sampling, chans


def load_graphtec(paths: Sequence[str]) -> GraphtecRecord:
    """Read and merge GL260 files (in time order). Overlapping files raise; gaps between files are kept."""
    if isinstance(paths, str):
        paths = [paths]
    parsed = sorted((_parse_file(p) + (p,) for p in paths), key=lambda r: r[0][0])
    start = parsed[0][0][0]
    t_all, I_all, V_all, T_all, bounds = [], [], [], [], []
    sampling = parsed[0][4]
    chans = parsed[0][5]
    last = -np.inf
    for ts, I, V, T, samp, ch, path in parsed:
        if abs(samp - sampling) > 1e-9:
            raise ValueError(f"{path}: sampling {samp} s differs from {sampling} s in the first file")
        t = np.array([(x - start).total_seconds() for x in ts])
        if t[0] <= last:
            raise ValueError(f"{path} overlaps the previous file")
        last = t[-1]
        bounds.append((float(t[0]), float(t[-1])))
        t_all.append(t), I_all.append(I), V_all.append(V), T_all.append(T)
    I = np.concatenate(I_all)
    V = np.concatenate(V_all)
    T = np.concatenate(T_all)
    return GraphtecRecord(
        t=np.concatenate(t_all), I=I, V=V, T_C=T, start=start, files=[p[-1] for p in parsed], sampling_s=sampling,
        channels=chans, n_missing={"I": int(np.isnan(I).sum()), "V": int(np.isnan(V).sum()),
                                   "T": int(np.isnan(T).sum())}, file_bounds=bounds)


# ---------------------------------------------------------------------------------------------------- detection
@dataclass
class Pulse:
    j: int
    t_on: float  # first on-sample, s
    t_last_on: float
    t_first_off: float
    t_next_on: Optional[float]  # next pulse start (None at the end of the record)
    t_star: float
    t_star_unc_s: float
    on_s: float
    off_s: float
    I_on: float  # mean over the last steady_s of the pulse, A
    V_on: float
    V_first_off: float
    jump_V: float  # V_on - V(first off sample)
    R_est: float  # jump / I_on (uses the first off sample, which may still be in transition)
    T_C: float  # mean salt temperature over the pulse
    Q_C: float  # cumulative |charge| from the start of the record to t*, C
    status: str = "ok"
    reasons: List[str] = field(default_factory=list)


def detect_pulses(rec: GraphtecRecord, on_threshold_A: float = 0.5, min_on_s: float = 30.0,
                  min_off_s: float = 2.0, max_abs_current_A: float = 100.0, bad_margin_s: float = 5.0,
                  steady_s: float = 2.0, t_star_rule: str = "midpoint", current_tol: float = 0.05) -> List[Pulse]:
    if t_star_rule not in ("midpoint", "last_on", "first_off"):
        raise ValueError("t_star_rule must be 'midpoint', 'last_on' or 'first_off'")
    t, I, V = rec.t, rec.I, rec.V
    bad = np.isnan(I) | np.isnan(V) | (np.abs(np.nan_to_num(I)) > max_abs_current_A)
    if bad.any():  # widen each bad sample by the margin
        m = int(round(bad_margin_s / rec.sampling_s))
        bad = np.convolve(bad.astype(int), np.ones(2 * m + 1, int), mode="same") > 0
    on = np.abs(np.nan_to_num(I)) > on_threshold_A
    d = np.diff(on.astype(int))
    starts = list(np.flatnonzero(d == 1) + 1)
    ends = list(np.flatnonzero(d == -1))  # last on-sample of each pulse
    if on[0]:
        starts = [0] + starts
    if on[-1]:
        ends = ends + [len(on) - 1]
    absI = np.abs(np.nan_to_num(I))
    charge = np.concatenate([[0.0], np.cumsum(0.5 * (absI[1:] + absI[:-1]) * np.diff(t))])

    pulses: List[Pulse] = []
    for j, (a, b) in enumerate(zip(starts, ends)):
        nxt = starts[j + 1] if j + 1 < len(starts) else None
        last_sample = b + 1 >= len(t)
        t_first_off = t[b + 1] if not last_sample else float("nan")
        if t_star_rule == "midpoint":
            ts_, unc = 0.5 * (t[b] + t_first_off), 0.5 * (t_first_off - t[b])
        elif t_star_rule == "last_on":
            ts_, unc = t[b], t_first_off - t[b]
        else:
            ts_, unc = t_first_off, t_first_off - t[b]
        steady = (t > t[b] - steady_s) & (t <= t[b])
        I_on = float(np.nanmean(I[steady]))
        V_on = float(np.nanmean(V[steady]))
        V_off = float(V[b + 1]) if not last_sample else float("nan")
        jump = V_on - V_off
        off_end = nxt - 1 if nxt is not None else len(t) - 1
        p = Pulse(j=j, t_on=float(t[a]), t_last_on=float(t[b]), t_first_off=float(t_first_off),
                  t_next_on=float(t[nxt]) if nxt is not None else None, t_star=float(ts_), t_star_unc_s=float(unc),
                  on_s=float(t[b] - t[a]), off_s=float(t[off_end] - t[b]) if not last_sample else 0.0,
                  I_on=I_on, V_on=V_on, V_first_off=V_off, jump_V=float(jump),
                  R_est=float(jump / I_on) if I_on != 0 else float("nan"),
                  T_C=float(np.nanmean(rec.T_C[a:b + 1])), Q_C=float(charge[b]))
        if p.on_s < min_on_s:
            p.reasons.append("short_on")
        if last_sample or p.off_s < min_off_s:
            p.reasons.append("short_off")
        if bad[a:off_end + 1].any():
            p.reasons.append("bad_samples")
        Iw = I[steady]
        if np.isfinite(Iw).all() and I_on != 0 and (Iw.max() - Iw.min()) > current_tol * abs(I_on):
            p.reasons.append("unsteady_current")
        if np.isfinite(jump) and np.sign(jump) != np.sign(I_on) and abs(jump) > 0:
            p.reasons.append("reversed_polarity")
        elif I_on < 0:
            p.reasons.append("negative_current")
        p.status = p.reasons[0] if p.reasons else "ok"
        pulses.append(p)
    return pulses


def to_run(rec: GraphtecRecord, pulses: Sequence[Pulse], area_m2: float, x_b: float, w_O: float = 0.0,
           T_K: Optional[float] = None, include: Optional[Sequence[int]] = None, name: str = "",
           max_T_spread_C: float = 5.0) -> Tuple[Run, dict]:
    """Run from the selected pulses (default: every 'ok' pulse). T_K defaults to the mean pulse temperature.

    Returns (run, report). The report lists what was used and excluded, and the temperature spread; a spread above
    max_T_spread_C raises, since the procedure uses one table temperature per run.
    """
    chosen = [p for p in pulses if (p.j in include if include is not None else p.status == "ok")]
    if not chosen:
        raise ValueError("no usable pulses")
    temps = np.array([p.T_C for p in chosen])
    spread = float(temps.max() - temps.min())
    if T_K is None:
        if spread > max_T_spread_C:
            raise ValueError(f"pulse temperatures span {spread:.1f} C (> {max_T_spread_C} C); split the run or "
                             f"pass T_K explicitly")
        T_K = float(temps.mean()) + 273.15
    cycles = [InterruptCycle(t_star=p.t_star, I_on=p.I_on, Q=p.Q_C / area_m2) for p in chosen]
    run = Run(t=rec.t, V=rec.V, cycles=cycles, T=T_K, w_O=w_O, x_b=x_b, area=area_m2,
              name=name or "+".join(os.path.basename(f) for f in rec.files))
    report = {
        "files": rec.files, "start": rec.start.isoformat(), "sampling_s": rec.sampling_s,
        "n_missing": rec.n_missing, "T_K": T_K, "T_spread_C": spread,
        "used": [p.j for p in chosen],
        "excluded": {p.j: p.reasons for p in pulses if p not in chosen},
        "t_star_unc_s": max(p.t_star_unc_s for p in chosen),
    }
    return run, report


def write_standard(run: Run, outdir: str, report: Optional[dict] = None) -> Tuple[str, str]:
    """Write run.csv and run_meta.json in the io.load_run format (plus the loader report, if given)."""
    os.makedirs(outdir, exist_ok=True)
    csv_path = os.path.join(outdir, "run.csv")
    np.savetxt(csv_path, np.column_stack([run.t, run.V]), delimiter=",", header="t_s,V", comments="", fmt="%.6f")
    meta = {"name": run.name, "T_K": run.T, "x_b": run.x_b, "w_O": run.w_O, "area_m2": run.area,
            "cycles": [{"t_star": c.t_star, "I_on": c.I_on, "Q": c.Q} for c in run.cycles]}
    if report is not None:
        meta["loader_report"] = report
    meta_path = os.path.join(outdir, "run_meta.json")
    json.dump(meta, open(meta_path, "w"), indent=2, default=str)
    return csv_path, meta_path


def format_table(pulses: Sequence[Pulse]) -> str:
    rows = [f"{'j':>3} {'t* (s)':>9} {'on (s)':>8} {'off (s)':>8} {'I_on (A)':>9} {'V_on (V)':>9} "
            f"{'jump (V)':>9} {'R_est':>8} {'T (C)':>7}  status"]
    for p in pulses:
        rows.append(f"{p.j:>3} {p.t_star:>9.1f} {p.on_s:>8.1f} {p.off_s:>8.1f} {p.I_on:>9.2f} {p.V_on:>9.3f} "
                    f"{p.jump_V:>9.3f} {p.R_est:>8.4f} {p.T_C:>7.1f}  {p.status}"
                    + (f" ({', '.join(p.reasons[1:])})" if len(p.reasons) > 1 else ""))
    return "\n".join(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--area", type=float, help="electrode area, m^2")
    ap.add_argument("--x-b", type=float, help="bath AlF3 fraction on the eq.-0 axis")
    ap.add_argument("--T-K", type=float, help="override the run temperature")
    ap.add_argument("--include", help="comma-separated pulse indices to use instead of every 'ok' pulse")
    ap.add_argument("--t-star-rule", default="midpoint", choices=["midpoint", "last_on", "first_off"])
    ap.add_argument("--on-threshold", type=float, default=0.5, help="A")
    ap.add_argument("--min-on", type=float, default=30.0, help="s")
    ap.add_argument("--min-off", type=float, default=2.0, help="s")
    ap.add_argument("--max-current", type=float, default=100.0, help="A; above this a sample is treated as bad")
    ap.add_argument("--out", help="write run.csv and run_meta.json here (needs --area and --x-b)")
    a = ap.parse_args(argv)

    rec = load_graphtec(a.files)
    print(f"files: {', '.join(os.path.basename(f) for f in rec.files)}")
    print(f"start {rec.start}, {len(rec.t)} samples at {rec.sampling_s} s, span {rec.t[-1]:.0f} s; "
          f"missing {rec.n_missing}; channels {rec.channels}")
    pulses = detect_pulses(rec, on_threshold_A=a.on_threshold, min_on_s=a.min_on, min_off_s=a.min_off,
                           max_abs_current_A=a.max_current, t_star_rule=a.t_star_rule)
    print(format_table(pulses))
    n_ok = sum(p.status == "ok" for p in pulses)
    print(f"{n_ok} of {len(pulses)} pulses ok; t* rule '{a.t_star_rule}', uncertainty ±{rec.sampling_s / 2:.2f} s")
    if a.out:
        if a.area is None or a.x_b is None:
            ap.error("--out needs --area and --x-b")
        include = [int(x) for x in a.include.split(",")] if a.include else None
        run, report = to_run(rec, pulses, a.area, a.x_b, T_K=a.T_K, include=include)
        c, m = write_standard(run, a.out, report)
        print(f"wrote {c} and {m}: {len(run.cycles)} interrupts, T = {run.T:.2f} K")
    return 0


if __name__ == "__main__":
    sys.exit(main())
