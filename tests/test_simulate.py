"""The simulator's output must be analysed back to its own truth (noiseless), through the file loaders."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np


from test_inverse import make_thermo  # noqa: E402
from mselec import ElectrochemicalSystem, ProcedureConfig, load_calib, load_run  # noqa: E402
from mselec.runs import Run  # noqa: E402
from mselec.system import Calibration  # noqa: E402
from mselec.thermo_table import TableThermo  # noqa: E402
from mselec import simulate  # noqa: E402
from mselec.validation.validate_electrochem import write_demo_table  # noqa: E402


def test_simulated_run_analyses_back_to_truth():
    with tempfile.TemporaryDirectory() as d:
        table = f"{d}/table.npz"
        write_demo_table(table, n=1000)
        out = f"{d}/sim"
        assert simulate.main(["--table", table, "--T-C", "650", "--c-T", "3000", "--out", out]) == 0
        truth = json.load(open(f"{out}/truth.json"))
        run = load_run(f"{out}/run.csv", f"{out}/run_meta.json")
        T_cal, R_cal, kf = load_calib(f"{out}/calib.csv")
        cal = ElectrochemicalSystem({650.0: None}).calibrate(T_cal, R_cal, kf)
        cfg = ProcedureConfig(**json.load(open(f"{out}/config.json")))
        th = TableThermo.from_npz(table, 650.0, 0)
        system = ElectrochemicalSystem({650.0: th}, cfg, cal)
        res = system.analyze(run)
        assert abs(system.t_Al - truth["t_Al"]) < 1e-5, (system.t_Al, truth["t_Al"])
        for r, Kt in zip(res, truth["K_c"]):
            assert not r.flags, r.flags
            assert abs(r.K_c / Kt - 1) < 1e-3, (r.K_c, Kt)
            assert abs(r.R_ohm - truth["R_ohm"]) < 1e-6


def test_noise_option_changes_samples_not_truth():
    with tempfile.TemporaryDirectory() as d:
        table = f"{d}/table.npz"
        write_demo_table(table, n=1000)
        simulate.main(["--table", table, "--T-C", "650", "--c-T", "3000", "--out", f"{d}/a"])
        simulate.main(["--table", table, "--T-C", "650", "--c-T", "3000", "--out", f"{d}/b",
                       "--noise-sd", "1e-4", "--seed", "5"])
        a = np.loadtxt(f"{d}/a/run.csv", delimiter=",", skiprows=1)
        b = np.loadtxt(f"{d}/b/run.csv", delimiter=",", skiprows=1)
        assert np.allclose(a[:, 0], b[:, 0])
        assert 5e-5 < np.std(b[:, 1] - a[:, 1]) < 2e-4
        ta, tb = json.load(open(f"{d}/a/truth.json")), json.load(open(f"{d}/b/truth.json"))
        assert ta["K_c"] == tb["K_c"] and ta["t_Al"] == tb["t_Al"]


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} tests passed")
