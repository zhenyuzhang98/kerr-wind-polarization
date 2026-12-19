"""Kerr disk light, one disk return, and polarized wind scattering."""

from .analysis import critical_inclinations, fold_bands, polarization_components
from .rays import direct_source
from .reflection import returned_source
from .wind import WindResult, simulate

__all__ = [
    "WindResult",
    "critical_inclinations",
    "direct_source",
    "fold_bands",
    "polarization_components",
    "returned_source",
    "simulate",
]
__version__ = "0.2.0"
