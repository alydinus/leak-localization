"""Pipe acoustics: wave speed per material and the TDOA <-> position relation.

Conventions used across the project:
  * sensor 1 sits at x = 0, sensor 2 at x = D, the leak at 0 < x_L < D;
  * tau = t2 - t1 (arrival at sensor 2 minus arrival at sensor 1);
  * the leak distance from sensor 1 is d = (D - c * tau) / 2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WATER_BULK_MODULUS = 2.2e9  # Pa
WATER_DENSITY = 1000.0  # kg/m^3
WATER_SOUND_SPEED = float(np.sqrt(WATER_BULK_MODULUS / WATER_DENSITY))  # ~1483 m/s


@dataclass(frozen=True)
class PipeMaterial:
    name: str
    youngs_modulus: float  # Pa
    inner_radius: float  # m
    wall_thickness: float  # m
    loss_factor: float  # material loss factor eta (wall damping)

    @property
    def wave_speed(self) -> float:
        return fluid_wave_speed(self.youngs_modulus, self.inner_radius, self.wall_thickness)


def fluid_wave_speed(E: float, a: float, h: float, B: float = WATER_BULK_MODULUS) -> float:
    """Speed of the fluid-dominated (n=0) wave in a water-filled pipe.

    Korteweg-type formula, valid below the ring frequency (Pinnington & Briscoe 1994;
    Muggleton et al. 2002): c = c_f / sqrt(1 + 2 B a / (E h)).
    """
    return WATER_SOUND_SPEED / np.sqrt(1.0 + 2.0 * B * a / (E * h))


# Nominal 150 mm (6") municipal pipes. Loss factors after Gao et al. (2004) and
# Muggleton et al. (2002): plastic walls damp strongly, metal walls barely.
MATERIALS: dict[str, PipeMaterial] = {
    # The Aghashahi et al. (2023) testbed: 152.4 mm schedule-80 PVC.
    "pvc_150_sch80": PipeMaterial("pvc_150_sch80", 3.3e9, 0.0731, 0.01097, 0.06),
    "pvc": PipeMaterial("pvc", 3.3e9, 0.0750, 0.0080, 0.06),
    "pe": PipeMaterial("pe", 0.9e9, 0.0690, 0.0136, 0.08),
    "cast_iron": PipeMaterial("cast_iron", 100e9, 0.0760, 0.0100, 0.01),
    "ductile_iron": PipeMaterial("ductile_iron", 170e9, 0.0780, 0.0070, 0.01),
    "steel": PipeMaterial("steel", 200e9, 0.0780, 0.0060, 0.005),
}


def tdoa_to_position(tau: np.ndarray | float, spacing: np.ndarray | float, c: np.ndarray | float):
    """Leak distance from sensor 1 given tau = t2 - t1: d = (D - c*tau) / 2."""
    return (np.asarray(spacing) - np.asarray(c) * np.asarray(tau)) / 2.0


def position_to_tdoa(x_leak: np.ndarray | float, spacing: np.ndarray | float, c: np.ndarray | float):
    """Inverse of tdoa_to_position: tau = (D - 2 x_L) / c."""
    return (np.asarray(spacing) - 2.0 * np.asarray(x_leak)) / np.asarray(c)
