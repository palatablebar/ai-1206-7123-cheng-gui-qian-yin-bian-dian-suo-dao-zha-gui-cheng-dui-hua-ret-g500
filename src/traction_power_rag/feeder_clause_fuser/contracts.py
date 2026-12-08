"""Data contracts for heterogeneous BM25 + semantic cosine RRF clause fusion."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class FusionConfig:
    """Hyperparameters governing BM25, semantic projection, and RRF rank fusion."""

    rrf_k: int = 60
    bm25_weight: float = 0.55
    semantic_weight: float = 0.45
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    embedding_dim: int = 64

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FusionConfig":
        """Build FusionConfig from JSON policy dictionary."""
        return cls(
            rrf_k=int(data.get("rrf_k", 60)),
            bm25_weight=float(data.get("bm25_weight", 0.55)),
            semantic_weight=float(data.get("semantic_weight", 0.45)),
            bm25_k1=float(data.get("bm25_k1", 1.5)),
            bm25_b=float(data.get("bm25_b", 0.75)),
            embedding_dim=int(data.get("embedding_dim", 64)),
        )


@dataclass(frozen=True)
class FusionClauseDoc:
    """Legal, active SOP clause document prepared for retrieval scoring."""

    rev_id: str
    clause_id: str
    title: str
    voltage_level: str
    equipment_code: str
    content: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FusionClauseDoc":
        """Build a FusionClauseDoc from a clause dictionary."""
        return cls(
            rev_id=str(data["rev_id"]),
            clause_id=str(data["clause_id"]),
            title=str(data["title"]),
            voltage_level=str(data["voltage_level"]),
            equipment_code=str(data.get("equipment_code", "")),
            content=str(data["content"]),
        )


@dataclass(frozen=True)
class FusionQuery:
    """Single retrieval query with optional token sequence and explicit padding mask."""

    query_id: str
    query_text: str
    tokens: tuple[str, ...] = ()
    valid_mask: tuple[bool, ...] | None = None
    bm25_scale: float = 1.0
    semantic_scale: float = 1.0


@dataclass(frozen=True)
class FusedClauseCandidate:
    """Ranked candidate clause carrying sparse, semantic, and RRF scores."""

    rev_id: str
    clause_id: str
    title: str
    voltage_level: str
    content: str
    bm25_score: float
    semantic_score: float
    bm25_rank: int
    semantic_rank: int
    rrf_score: float
    combined_logit: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate result."""
        return asdict(self)


@dataclass(frozen=True)
class FusionSearchReport:
    """Ranked output for a single query across legal active clauses."""

    query_id: str
    candidates: tuple[FusedClauseCandidate, ...]
    corpus_size: int
    effective_token_count: int
    status_code: str = "FUSION_OK"

    def to_dict(self) -> dict[str, Any]:
        """Serialize single-query search report."""
        return {
            "query_id": self.query_id,
            "corpus_size": self.corpus_size,
            "effective_token_count": self.effective_token_count,
            "status_code": self.status_code,
            "candidates": [c.to_dict() for c in self.candidates],
        }


@dataclass(frozen=True)
class FusionBatchReport:
    """Batch-invariant search results across mixed-length padded queries."""

    reports: tuple[FusionSearchReport, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize batch fusion report."""
        return {"reports": [r.to_dict() for r in self.reports]}
