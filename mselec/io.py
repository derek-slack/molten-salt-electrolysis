"""Loaders for calibration files and lab runs.

These define the file formats the procedure reads. If the lab's files differ, change the loader here and nothing else.

Calibration CSV (reference melt, several temperatures): columns T_K, R_ohm, kappa_S_m.
Run CSV: columns t_s, V (interrupt-resolved voltage, 100 ms spacing).
Run metadata JSON: T_K, x_b, w_O, area_m2, name (optional), cycles = [{t_star, I_on, Q (optional)}, ...].
"""

from __future__ import annotations

import csv
import json
from typing import Callable, Tuple

import numpy as np

from .runs import InterruptCycle, Run


def load_calib(path: str) -> Tuple[np.ndarray, np.ndarray, Callable[[float], float]]:
    """Return (T_K sorted, R_ohm in the same order, kappa_ref(T) interpolating the file)."""
    rows = list(csv.DictReader(open(path)))
    T = np.array([float(r["T_K"]) for r in rows])
    R = np.array([float(r["R_ohm"]) for r in rows])
    k = np.array([float(r["kappa_S_m"]) for r in rows])
    o = np.argsort(T)
    T, R, k = T[o], R[o], k[o]
    return T, R, (lambda Tq: float(np.interp(Tq, T, k)))


def load_run(csv_path: str, meta_path: str) -> Run:
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    meta = json.load(open(meta_path))
    cycles = [InterruptCycle(t_star=float(c["t_star"]), I_on=float(c["I_on"]), Q=float(c.get("Q", 0.0)))
              for c in meta["cycles"]]
    return Run(t=data["t_s"], V=data["V"], cycles=cycles, T=float(meta["T_K"]),
               w_O=float(meta.get("w_O", 0.0)), x_b=float(meta["x_b"]), area=float(meta["area_m2"]),
               name=meta.get("name", ""))
