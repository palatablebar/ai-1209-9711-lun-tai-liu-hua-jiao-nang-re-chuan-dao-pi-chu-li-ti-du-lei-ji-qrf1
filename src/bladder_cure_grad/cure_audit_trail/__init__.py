"""Pre/post parity reconciliation summary and audit trail coordination."""

from .contracts import (
    AuditTrailReport,
    BatchPipelineConfig,
    ReconciliationRecord,
)
from .service import CureAuditCoordinator

# Retraction-triggered recompute reconciliation is coordinated here as well;
# re-export the public recovery surface so integrators can import it from the
# audit-trail package without depending on the new subpackage path.
from bladder_cure_grad.retraction_reconcile.contracts import (
    BatchRecomputeResult,
    RecoveryBudget,
    RecoveryPlan,
    RecoveryReport,
    RecoveryScopeDecision,
    RecoveryVersionFenceError,
    ReconciliationReport,
    SplitParityCase,
    SpikeExclusion,
    UnderCureWarning,
)
from bladder_cure_grad.retraction_reconcile.service import (
    BatchSourceRegistry,
    RecoveryPlanner,
    RetractionReconciler,
    SpikeFilter,
    WarningBoard,
)

__all__ = [
    "AuditTrailReport",
    "BatchPipelineConfig",
    "CureAuditCoordinator",
    "ReconciliationRecord",
    "BatchRecomputeResult",
    "BatchSourceRegistry",
    "RecoveryBudget",
    "RecoveryPlan",
    "RecoveryPlanner",
    "RecoveryReport",
    "RecoveryScopeDecision",
    "RecoveryVersionFenceError",
    "ReconciliationReport",
    "RetractionReconciler",
    "SpikeExclusion",
    "SpikeFilter",
    "SplitParityCase",
    "UnderCureWarning",
    "WarningBoard",
]
