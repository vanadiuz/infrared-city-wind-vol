"""Shared types from design/CONTRACT.md. Owned by the coordinator; lanes import, never edit."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
SIZE_M = 256.0
Z_TOP = 125.0                                        # m, highest level used
RHO_CP = 1.2 * 1005.0                                # J/(m3 K), constant: an assumption
G, T0, KAPPA = 9.81, 300.0, 0.40

@dataclass
class WindField:
    u: np.ndarray; v: np.ndarray; w: np.ndarray      # m/s [z,y,x], NaN = invalid
    cell: float; z: np.ndarray; direction: int; u_ref: float; source: str
    @property
    def fluid(self): return np.isfinite(self.u) & np.isfinite(self.v) & np.isfinite(self.w)

@dataclass
class HeatInputs:
    q_ground: np.ndarray                              # W/m2 [y,x]
    q_roof: np.ndarray                                # W/m2 [y,x]
    q_wall: dict                                      # xm,xp,ym,yp: W/m2 [z,y,x] on the fluid cell touching that face
    t_air: float
    provenance: dict = field(default_factory=dict)    # field -> real | model | mocked

@dataclass
class HeatResult:
    T: np.ndarray                                     # excess K [z,y,x], NaN = solid
    budget: float; richardson: float
    meta: dict = field(default_factory=dict)
