"""Electrochemical analysis of Al | melt | Al symmetric-cell runs (inverse procedure).

Implements "Estimating K and R_Omega at Each Current Interrupt" (Nov 2026). Forward simulation is out of scope.
"""

from .graphtec import GraphtecRecord, Pulse, detect_pulses, load_graphtec, to_run, write_standard
from .io import load_calib, load_run
from .mc import DrawSpec, estimate_V_noise, run_monte_carlo
from .system import Calibration, ElectrochemicalSystem, ProcedureConfig
from .thermo_table import OutOfTable, TableThermo
from .runs import InterruptCycle, InterruptResult, Run

__all__ = [
    "Calibration",
    "GraphtecRecord",
    "Pulse",
    "detect_pulses",
    "load_graphtec",
    "to_run",
    "write_standard",
    "DrawSpec",
    "ElectrochemicalSystem",
    "InterruptCycle",
    "InterruptResult",
    "OutOfTable",
    "ProcedureConfig",
    "Run",
    "TableThermo",
    "estimate_V_noise",
    "load_calib",
    "load_run",
    "run_monte_carlo",
]