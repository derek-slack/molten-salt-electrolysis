"""Input and output containers for the inverse interrupt procedure.

Units: V, A, s, K for temperature, m^2 for area. Composition x is the eq.-0 variable of the method note:
x = n_AlF3 / (n_AlF3 + n_R), R counted per charge equivalent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class InterruptCycle:
    """One current pulse ending at an interrupt, followed by relaxation.

    t_star : interrupt time t*_j [s]
    I_on   : cell current just before the interrupt, I_j [A]
    Q      : cumulative charge per area up to t*_j [C/m^2] (document Section 3, step 3)
    """

    t_star: float
    I_on: float
    Q: float = 0.0


@dataclass
class Run:
    """Everything the inverse procedure needs from one experimental run.

    Voltage is sampled at 100 ms spacing (document Section 1). t and V cover the whole run;
    cycles mark each interrupt. T is in kelvin.
    """

    t: np.ndarray  # [s]
    V: np.ndarray  # [V]
    cycles: List[InterruptCycle]
    T: float  # [K]
    w_O: float  # oxide content; only 0 is supported (the activity tables are oxide-free)
    x_b: float  # bulk AlF3 mole fraction, eq.-0 variable
    area: float  # geometric electrode area A [m^2]
    name: str = ""

    def __post_init__(self) -> None:
        self.t = np.asarray(self.t, dtype=float)
        self.V = np.asarray(self.V, dtype=float)
        if self.t.shape != self.V.shape:
            raise ValueError("t and V must have the same shape")
        if not 0.0 < self.x_b < 1.0:
            raise ValueError("x_b must lie strictly between 0 and 1")
        if self.area <= 0:
            raise ValueError("electrode area must be positive")


@dataclass
class InterruptResult:
    """Per-interrupt output (document Sections 4.1 and 4.5)."""

    j: int
    i_j: Optional[float] = None  # current density I_j / A [A/m^2]
    V_on: Optional[float] = None  # on-voltage at the interrupt [V]
    K_c: Optional[float] = None  # cathode transport coefficient [mol m^-2 s^-1]
    R_ohm: Optional[float] = None  # ohmic resistance R_Omega,j [Ohm]
    tau: Optional[float] = None  # relaxation time [s]
    eta_tot: Optional[float] = None  # overpotential at the interrupt [V]
    eta_a: Optional[float] = None  # anode share [V]
    eta_c: Optional[float] = None  # cathode share [V]
    x_c: Optional[float] = None  # cathode surface composition
    x_a: Optional[float] = None  # anode surface composition
    flags: List[str] = field(default_factory=list)
