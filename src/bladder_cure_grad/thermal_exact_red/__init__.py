"""Compensated fixed-scale integer exact summation across curing cavities."""

from .contracts import (
    FIXED_SCALE,
    ExactAccumulatorState,
    ExactReductionOutput,
    ReducedCavityBucket,
)
from .service import FixedScaleThermalReducer

__all__ = [
    "ExactAccumulatorState",
    "ExactReductionOutput",
    "FIXED_SCALE",
    "FixedScaleThermalReducer",
    "ReducedCavityBucket",
]
