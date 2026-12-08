"""Feeder clause dual-stream RRF retriever and batch-invariant ranker subpackage."""

from traction_power_rag.feeder_clause_fuser.contracts import (
    FusedClauseCandidate,
    FusionBatchReport,
    FusionClauseDoc,
    FusionConfig,
    FusionQuery,
    FusionSearchReport,
)
from traction_power_rag.feeder_clause_fuser.service import FeederClauseFuserService

__all__ = [
    "FeederClauseFuserService",
    "FusedClauseCandidate",
    "FusionBatchReport",
    "FusionClauseDoc",
    "FusionConfig",
    "FusionQuery",
    "FusionSearchReport",
]
