
"""Electrochemical analysis of Al | melt | Al symmetric-cell runs (inverse procedure).

Implements "Estimating K and R_Omega at Each Current Interrupt" (Nov 2026). Forward simulation is out of scope.
"""

from .system import Calibration, ElectrochemicalSystem, ProcedureConfig
from .thermo_table import OutOfTable, TableThermo
from .runs import InterruptCycle, InterruptResult, Run

__all__ = [
    "Calibration",
    "ElectrochemicalSystem",
    "ProcedureConfig",
    "OutOfTable",
    "TableThermo",
    "InterruptCycle",
    "InterruptResult",
    "Run",
]
