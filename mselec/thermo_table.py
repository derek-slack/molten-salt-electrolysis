"""Table-backed thermodynamic provider for the inverse interrupt procedure.

Input: ln a(AlF3) and Gamma = d ln a / d ln x on the eq.-0 composition grid, for one temperature and one parameter
draw. This is the output of jax_activity_table.py, or any table in the same variable.

Functions of x used by the procedure:
    Phi'(x) = Gamma(x) (1 + 2x) / (1 - x)        (eq. 1b)
    Phi(x)  = integral of Phi'                    (relative to the first table point)
    I(x)    = integral of Phi'(s)/s ds            (the eta integrals of eq. 2 are differences of I)
Phi and I are cumulative trapezoid integrals on the table grid, interpolated with PCHIP. PCHIP is monotone, so Phi
stays increasing and its inverse is well defined (Phi is strictly increasing wherever Gamma > 0).

Nothing is extrapolated: x outside the table, or Phi outside its range, raises OutOfTable.
"""

from __future__ import annotations

import json
from typing import Optional, Tuple

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator


class OutOfTable(ValueError):
    """A composition or potential is outside the tabulated range."""


class TableThermo:
    def __init__(self, x, gamma, lna=None, T_C=None, meta=None, liquid_window: Optional[Tuple[float, float]] = None):
        x = np.asarray(x, float)
        gamma = np.asarray(gamma, float)
        if x.ndim != 1 or x.shape != gamma.shape:
            raise ValueError("x and gamma must be 1-D arrays of the same length")
        if np.any(np.diff(x) <= 0):
            raise ValueError("x must be strictly increasing")
        if not np.all(np.isfinite(gamma)) or np.any(gamma <= 0):
            raise ValueError("Gamma must be finite and positive (Phi must be strictly increasing)")
        if x[0] <= 0.0 or x[-1] >= 1.0:
            raise ValueError("x must lie strictly inside (0, 1)")
        self.x = x
        self.gamma = gamma
        self.lna = None if lna is None else np.asarray(lna, float)
        self.T_C = T_C
        self.meta = dict(meta or {})
        self.liquid_window = liquid_window
        self.x_lo = float(x[0])
        self.x_hi = float(x[-1])

        dphi = gamma * (1.0 + 2.0 * x) / (1.0 - x)
        phi = cumulative_trapezoid(dphi, x, initial=0.0)
        I = cumulative_trapezoid(dphi / x, x, initial=0.0)
        self._phi = PchipInterpolator(x, phi)
        self._phi_inv = PchipInterpolator(phi, x)
        self._dphi = PchipInterpolator(x, dphi)
        self._I = PchipInterpolator(x, I)
        self._phi_lo = 0.0
        self._phi_hi = float(phi[-1])

    # ------------------------------------------------------------------ evaluation
    def _x(self, x):
        x = np.asarray(x, float)
        if np.any(x < self.x_lo - 1e-12) or np.any(x > self.x_hi + 1e-12):
            raise OutOfTable(f"x outside the table [{self.x_lo:.4f}, {self.x_hi:.4f}]")
        return np.clip(x, self.x_lo, self.x_hi)

    def phi(self, x):
        return self._phi(self._x(x))

    def dphi(self, x):
        return self._dphi(self._x(x))

    def I(self, x):
        return self._I(self._x(x))

    def phi_range(self) -> Tuple[float, float]:
        return self._phi_lo, self._phi_hi

    def phi_inv(self, p):
        p = np.asarray(p, float)
        if np.any(p < self._phi_lo - 1e-12) or np.any(p > self._phi_hi + 1e-12):
            raise OutOfTable(f"Phi outside the table range [{self._phi_lo:.4f}, {self._phi_hi:.4f}]")
        return self._phi_inv(np.clip(p, self._phi_lo, self._phi_hi))

    def in_liquid_window(self, x) -> bool:
        if self.liquid_window is None:
            return True
        lo, hi = self.liquid_window
        return bool(lo <= float(x) <= hi)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_npz(cls, path: str, T_C: float, draw: int = 0) -> "TableThermo":
        """Load one (temperature, draw) slice of a jax_activity_table.py output."""
        Z = np.load(path, allow_pickle=True)
        Tc = np.asarray(Z["T_C"], float)
        k = np.flatnonzero(np.abs(Tc - T_C) < 1e-6)
        if k.size == 0:
            raise OutOfTable(f"table temperatures {Tc.tolist()} C do not include {T_C} C")
        it = int(k[0])
        window = None
        if "edge_x" in Z.files:
            ed = np.asarray(Z["edge_draw"], int)
            et = np.asarray(Z["edge_T_C"], float)
            es = np.asarray(Z["edge_side"]).astype(str)
            ex = np.asarray(Z["edge_x"], float)
            est = np.asarray(Z["edge_state"]).astype(str)
            sel = (ed == draw) & (np.abs(et - T_C) < 1e-6) & (est == "ok")
            lo = ex[sel & (es == "low")]
            hi = ex[sel & (es == "high")]
            if lo.size == 1 and hi.size == 1 and np.isfinite(lo[0]) and np.isfinite(hi[0]):
                window = (float(lo[0]), float(hi[0]))
        meta = json.loads(str(Z["meta"])) if "meta" in Z.files else {}
        return cls(Z["x"], np.asarray(Z["gamma"], float)[draw, it], lna=np.asarray(Z["lna"], float)[draw, it],
                   T_C=float(Tc[it]), meta=meta, liquid_window=window)
