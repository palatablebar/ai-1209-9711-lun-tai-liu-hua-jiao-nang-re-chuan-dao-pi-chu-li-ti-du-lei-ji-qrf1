"""Retraction-entry recompute reconciliation and budgeted freeze recovery."""

from .contracts import (
    BatchRecomputeResult,
    CleanBatch,
    MissingBatchSourceError,
    RecoveryBudget,
    RecoveryEntry,
    RecoveryPlan,
    RecoveryReport,
    RecoveryScopeDecision,
    RecoveryVersionFenceError,
    RegisteredBatchSource,
    ReconciliationReport,
    SplitParityCase,
    SpikeExclusion,
    UnderCureWarning,
)
from .service import (
    BatchSourceRegistry,
    RecoveryPlanner,
    RetractionReconciler,
    SettlementEngine,
    SpikeFilter,
    WarningBoard,
    RecoveryCoordinator,
    RecoveryManager,
    RecoveryReconciler,
    ReconciliationEngine,
    RetractionReconciliationService,
    RetractionRecoveryPlanner,
    SpikeDetector,
    run_retraction_reconciliation,
    reconcile_after_retraction,
    source_digest,
    stable_digest,
)

# Contract name aliases used by alternative integrations/tests.
RecoveryResult = RecoveryReport
ReconciliationResult = ReconciliationReport
RecoveryScope = RecoveryScopeDecision
RecoveryLimits = RecoveryBudget
CureWarning = UnderCureWarning

__all__ = [
    "BatchRecomputeResult",
    "BatchSourceRegistry",
    "CleanBatch",
    "CureWarning",
    "MissingBatchSourceError",
    "RecoveryBudget",
    "RecoveryCoordinator",
    "RecoveryEntry",
    "RecoveryLimits",
    "RecoveryManager",
    "RecoveryPlan",
    "RecoveryPlanner",
    "RecoveryReport",
    "RecoveryResult",
    "RecoveryReconciler",
    "RecoveryScope",
    "RecoveryScopeDecision",
    "RecoveryVersionFenceError",
    "RegisteredBatchSource",
    "ReconciliationEngine",
    "ReconciliationReport",
    "ReconciliationResult",
    "RetractionReconciler",
    "RetractionReconciliationService",
    "RetractionRecoveryPlanner",
    "SettlementEngine",
    "SpikeDetector",
    "SpikeExclusion",
    "SpikeFilter",
    "SplitParityCase",
    "UnderCureWarning",
    "WarningBoard",
    "reconcile_after_retraction",
    "run_retraction_reconciliation",
    "source_digest",
    "stable_digest",
]
