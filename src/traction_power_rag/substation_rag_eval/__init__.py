"""Offline RAG evaluation harness subpackage with safe empty-pool bucketing."""

from traction_power_rag.substation_rag_eval.contracts import (
    CaseEvaluationDetail,
    EvalBucket,
    EvalCaseInput,
    EvalPredictionInput,
    EvalReport,
)
from traction_power_rag.substation_rag_eval.service import SubstationRagEvalService

__all__ = [
    "CaseEvaluationDetail",
    "EvalBucket",
    "EvalCaseInput",
    "EvalPredictionInput",
    "EvalReport",
    "SubstationRagEvalService",
]
