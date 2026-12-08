"""Data contracts for offline substation RAG Recall@k, MRR, and faithfulness evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class EvalBucket(str, Enum):
    """Explicit evaluation strata separating rankable cases from empty-positive and ACL-empty pools."""

    STANDARD = "STANDARD"
    EMPTY_POSITIVES = "EMPTY_POSITIVES"
    EMPTY_ACL_POOL = "EMPTY_ACL_POOL"


@dataclass(frozen=True)
class EvalCaseInput:
    """Ground-truth evaluation case for a traction substation switching query."""

    case_id: str
    operator_id: str
    role_level: str
    query_utc: str
    utterance: str
    history: tuple[str, ...] = ()
    relevant_rev_ids: tuple[str, ...] = ()
    expected_abstain: bool = False
    expected_abstain_code: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalCaseInput":
        """Build EvalCaseInput from JSON test case."""
        return cls(
            case_id=str(data["case_id"]),
            operator_id=str(data.get("operator_id", "OP-EVAL")),
            role_level=str(data.get("role_level", "AC_35KV")),
            query_utc=str(data.get("query_utc", "2026-06-15T01:00:00Z")),
            utterance=str(data["utterance"]),
            history=tuple(str(h) for h in (data.get("history") or ())),
            relevant_rev_ids=tuple(str(r) for r in (data.get("relevant_rev_ids") or ())),
            expected_abstain=bool(data.get("expected_abstain", False)),
            expected_abstain_code=(
                str(data["expected_abstain_code"])
                if data.get("expected_abstain_code") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class EvalPredictionInput:
    """Pipeline prediction record aligned to an EvalCaseInput."""

    case_id: str
    retrieved_rev_ids: tuple[str, ...]
    cited_rev_ids: tuple[str, ...]
    decision: str
    abstain_code: str | None
    sentence_support_ratio: float
    admitted_pool_size: int
    acl_denied: bool = False


@dataclass(frozen=True)
class CaseEvaluationDetail:
    """Per-case metric breakdown and assigned safety bucket."""

    case_id: str
    bucket: str
    recall_at_k: float | None
    reciprocal_rank: float | None
    citation_faithfulness: float | None
    abstain_correct: bool | None
    status_note: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-case metric detail."""
        return asdict(self)


@dataclass(frozen=True)
class EvalReport:
    """Aggregate offline evaluation summary across standard, empty-positive, and ACL-empty buckets."""

    status_code: str
    top_k: int
    total_cases: int
    rankable_cases: int
    empty_positive_cases: int
    empty_acl_pool_cases: int
    recall_at_k: float
    mrr: float
    citation_faithfulness: float
    ood_abstain_accuracy: float
    acl_abstain_accuracy: float
    overall_abstain_accuracy: float
    details: tuple[CaseEvaluationDetail, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize aggregate evaluation report."""
        return {
            "status_code": self.status_code,
            "top_k": self.top_k,
            "total_cases": self.total_cases,
            "rankable_cases": self.rankable_cases,
            "empty_positive_cases": self.empty_positive_cases,
            "empty_acl_pool_cases": self.empty_acl_pool_cases,
            "recall_at_k": round(self.recall_at_k, 6),
            "mrr": round(self.mrr, 6),
            "citation_faithfulness": round(self.citation_faithfulness, 6),
            "ood_abstain_accuracy": round(self.ood_abstain_accuracy, 6),
            "acl_abstain_accuracy": round(self.acl_abstain_accuracy, 6),
            "overall_abstain_accuracy": round(self.overall_abstain_accuracy, 6),
            "details": [d.to_dict() for d in self.details],
        }
