"""Thermal sensor scaling, sentinel isolation, and zero-contribution padding mask."""

from .contracts import (
    MaskConfig,
    MaskedBatchResult,
    NormalizedProbe,
    ProbeMoments,
)
from .service import CavityZeroMasker

__all__ = [
    "CavityZeroMasker",
    "MaskConfig",
    "MaskedBatchResult",
    "NormalizedProbe",
    "ProbeMoments",
]
