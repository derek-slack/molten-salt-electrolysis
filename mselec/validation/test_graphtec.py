"""Tests for the GL260 loader: parsing, file merging, pulse classification, Run construction."""

import json
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from saltdb.electrochem.graphtec import detect_pulses, load_graphtec, to_run, write_standard  # noqa: E402
from saltdb.electrochem.io import load_run  # noqa: E402

HEADER = """Vendor,"GRAPHTEC Corporation"\r
Model,"GL260"\r
Sampling interval,200ms\r
AMP settings\r
CH,Signal name,Amp,Input,Range,Temperature Range,Filter,Span,,Unit,Color,,,Line Width\r
CH1,"Current","M",DC,50mV,,Off,+250.00,-250.00,[A],28,5,6,0\r
CH2,"Voltage","M",DC,20V,,Off,+10.000,-10.000,[V],0,13,23,0\r
CH3,"Salt temperature","M",TEMP,TC_K,2000degC,Off,+2000.0,-200.0,[degC],9,22,8,0\r
Data\r
Number,Date&Time,ms,CH1,CH2,CH3,Alarm1-10,AlarmOut\r
NO.,Time,ms,"A","V","degC","A1234567890","AO1234"\r
"""


def segment_plan():
    """(duration_s, current_A, on_voltage_V, kind). Off periods relax as 0.05 + 0.1 exp(-t/10)."""
    return [
        ("off", 10.0, 0.0),
        ("on", 60.0, 10.0),      # pulse 0: ok
        ("off", 20.0, 0.0),
        ("on", 60.0, 10.0),      # pulse 1: ok
        ("off", 20.0, 0.0),
        ("on", 10.0, 10.0),      # pulse 2: short_on
        ("off", 20.0, 0.0),
        ("on", 60.0, -10.0),     # pulse 3: reversed polarity (negative current, positive jump)
        ("off", 20.0, 0.0),
        ("on", 60.0, 10.0),      # pulse 4: bad samples during the off period
        ("off", 20.0, 0.0),
    ]


def write_file(path, start, plan, bad_window=None, index0=1):
    lines = [HEADER]
    t = 0.0
    n = index0
    for kind, dur, cur in plan:
        steps = int(round(dur / 0.2))
        for k in range(steps):
            tau = k * 0.2
            if kind == "on":
                I = cur
                V = 0.05 + 0.1 * abs(cur)  # jump of +1 V for +10 A ... and for -10 A (reversed sign)
            else:
                I = 0.0
                V = 0.05 + 0.1 * np.exp(-tau / 10.0)
            stamp = start + timedelta(seconds=t)
            Is = "-------" if bad_window and bad_window[0] <= t <= bad_window[1] else f"{I:+.2f}"
            lines.append(f"{n:>10},{stamp:%Y/%m/%d %H:%M:%S},{stamp.microsecond // 1000:>3},  {Is}, {V:+.3f}, "
                         f"+655.0,LLLLLLLLLL,LLLL\r\n")
            t += 0.2
            n += 1
    Path(path).write_text("".join(lines), encoding="latin-1")
    return t


def test_classification_and_run():
    with tempfile.TemporaryDirectory() as d:
        start = datetime(2026, 11, 26, 4, 30, 0)
        plan = segment_plan()
        # bad readings inside pulse 4's off period: on 60 s starts at 10+60+20+60+20+10+20+60+20 = 280 s
        write_file(f"{d}/a.csv", start, plan, bad_window=(345.0, 346.0))
        rec = load_graphtec([f"{d}/a.csv"])
        assert rec.sampling_s == 0.2 and rec.n_missing["I"] > 0
        pulses = detect_pulses(rec)
        status = [p.status for p in pulses]
        assert status == ["ok", "ok", "short_on", "reversed_polarity", "bad_samples"], status
        p0 = pulses[0]
        assert abs(p0.I_on - 10.0) < 1e-9 and abs(p0.t_star_unc_s - 0.1) < 1e-9
        assert abs(p0.t_star - (p0.t_last_on + 0.1)) < 1e-9  # midpoint rule
        run, report = to_run(rec, pulses, area_m2=1e-3, x_b=0.47)
        assert report["used"] == [0, 1] and set(report["excluded"]) == {2, 3, 4}
        assert abs(run.T - (655.0 + 273.15)) < 1e-9
        c, m = write_standard(run, f"{d}/std", report)
        back = load_run(c, m)
        assert len(back.cycles) == 2 and abs(back.cycles[1].t_star - run.cycles[1].t_star) < 1e-6
        assert json.load(open(m))["loader_report"]["used"] == [0, 1]


def test_merge_two_files_keeps_gap():
    with tempfile.TemporaryDirectory() as d:
        start = datetime(2026, 11, 26, 1, 0, 0)
        plan = [("off", 10.0, 0.0), ("on", 60.0, 10.0), ("off", 20.0, 0.0)]
        dur = write_file(f"{d}/1.csv", start, plan)
        write_file(f"{d}/2.csv", start + timedelta(seconds=dur + 55.0), plan)
        rec = load_graphtec([f"{d}/2.csv", f"{d}/1.csv"])  # order on the command line does not matter
        assert rec.files[0].endswith("1.csv")
        gap = rec.file_bounds[1][0] - rec.file_bounds[0][1]
        assert abs(gap - 55.2) < 1e-6, gap
        assert [p.status for p in detect_pulses(rec)] == ["ok", "ok"]


def test_t_star_rules():
    with tempfile.TemporaryDirectory() as d:
        write_file(f"{d}/a.csv", datetime(2026, 1, 1), [("off", 10.0, 0.0), ("on", 60.0, 10.0), ("off", 20.0, 0.0)])
        rec = load_graphtec(f"{d}/a.csv")
        a = detect_pulses(rec, t_star_rule="last_on")[0]
        b = detect_pulses(rec, t_star_rule="first_off")[0]
        assert abs(b.t_star - a.t_star - 0.2) < 1e-9


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} tests passed")
