"""Piecewise Arrhenius heat-equivalent gradient accumulation and step scheduling."""

from .contracts import (
    ArrheniusConfig,
    CavityCureContribution,
    GradAccumResult,
)
from .service import CureEtaAccumulator

__all__ = [
    "ArrheniusConfig",
    "CavityCureContribution",
    "CureEtaAccumulator",
    "GradAccumResult",
]
