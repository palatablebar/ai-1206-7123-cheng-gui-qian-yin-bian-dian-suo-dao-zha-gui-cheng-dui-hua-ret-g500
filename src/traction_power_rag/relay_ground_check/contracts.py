"""Data contracts for sentence-level citation grounding and OOD abstention."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


ABSTAIN_ACL_DENIED = "ACL_DENIED"
ABSTAIN_INSUFFICIENT_EVIDENCE = "ABSTAIN_INSUFFICIENT_EVIDENCE"
ABSTAIN_PRECONDITION_BLOCKED = "PRECONDITION_BLOCKED"


@dataclass(frozen=True)
class GroundingConfig:
    """Calibration and abstention thresholds for citation grounding verification."""

    temperature: float = 0.45
    max_free_energy: float = -1.05
    max_energy_gap: float = -0.45
    min_confidence: float = 0.25
    min_sentence_support: float = 0.45
    min_top_rrf_score: float = 0.008

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GroundingConfig":
        """Build GroundingConfig from JSON policy dictionary."""
        return cls(
            temperature=float(data.get("temperature", 0.45)),
            max_free_energy=float(data.get("max_free_energy", -1.05)),
            max_energy_gap=float(data.get("max_energy_gap", -0.45)),
            min_confidence=float(data.get("min_confidence", 0.25)),
            min_sentence_support=float(data.get("min_sentence_support", 0.45)),
            min_top_rrf_score=float(data.get("min_top_rrf_score", 0.008)),
        )


@dataclass(frozen=True)
class GroundedCandidate:
    """Candidate SOP revision passed into grounding and probability calibration."""

    rev_id: str
    title: str
    voltage_level: str
    content: str
    rrf_score: float
    combined_logit: float
    bm25_score: float = 0.0
    semantic_score: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GroundedCandidate":
        """Build a GroundedCandidate from JSON dictionary."""
        return cls(
            rev_id=str(data["rev_id"]),
            title=str(data.get("title", "")),
            voltage_level=str(data.get("voltage_level", "")),
            content=str(data["content"]),
            rrf_score=float(data.get("rrf_score", 0.0)),
            combined_logit=float(data.get("combined_logit", 0.0)),
            bm25_score=float(data.get("bm25_score", 0.0)),
            semantic_score=float(data.get("semantic_score", 0.0)),
        )


@dataclass(frozen=True)
class GroundingRequest:
    """Input payload to verify candidate evidence and optional draft answer sentences."""

    query_text: str
    candidates: tuple[GroundedCandidate, ...]
    acl_denied: bool = False
    denied_reason_codes: tuple[str, ...] = ()
    draft_answer: str | None = None
    no_active_editions: bool = False
    precondition_blocked: bool = False
    precondition_reason_codes: tuple[str, ...] = ()


@dataclass(frozen=True)
class SentenceGrounding:
    """Verification outcome for a single checklist sentence against admitted evidence."""

    sentence: str
    supported: bool
    best_rev_id: str | None
    support_ratio: float
    matched_terms: tuple[str, ...]
    evidence_excerpt: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize sentence grounding record."""
        return asdict(self)


@dataclass(frozen=True)
class GroundingDecision:
    """Final calibrated grounding and abstention decision with citation audit trail."""

    decision: str
    abstain_code: str | None
    abstain_reasons: tuple[str, ...]
    ood_triggered: bool
    calibrated_probs: tuple[float, ...]
    top_confidence: float
    helmholtz_free_energy: float
    free_energy_gap: float
    cited_rev_ids: tuple[str, ...]
    sentence_groundings: tuple[SentenceGrounding, ...]
    overall_support_ratio: float
    checklist_answer: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize grounding decision into JSON dictionary."""
        return {
            "decision": self.decision,
            "abstain_code": self.abstain_code,
            "abstain_reasons": list(self.abstain_reasons),
            "ood_triggered": self.ood_triggered,
            "calibrated_probs": [round(p, 8) for p in self.calibrated_probs],
            "top_confidence": round(self.top_confidence, 8),
            "helmholtz_free_energy": round(self.helmholtz_free_energy, 8),
            "free_energy_gap": round(self.free_energy_gap, 8),
            "cited_rev_ids": list(self.cited_rev_ids),
            "sentence_groundings": [sg.to_dict() for sg in self.sentence_groundings],
            "overall_support_ratio": round(self.overall_support_ratio, 6),
            "checklist_answer": self.checklist_answer,
        }
