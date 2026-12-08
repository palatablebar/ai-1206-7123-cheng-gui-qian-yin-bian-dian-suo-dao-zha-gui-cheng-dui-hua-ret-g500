"""Data contracts for pre-retrieval voltage qualification ACL pruning."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


ROLE_RANK: dict[str, int] = {
    "TRAINEE_OBSERVER": 0,
    "DC_1500V": 1,
    "AC_35KV": 2,
    "MAIN_110KV": 3,
}

EFFECT_RANK: dict[str, int] = {
    "ALLOW": 0,
    "DENY": 1,
}


@dataclass(frozen=True)
class OperatorCredential:
    """Operator identity and certified voltage qualification role."""

    operator_id: str
    role_level: str

    def __post_init__(self) -> None:
        if self.role_level not in ROLE_RANK:
            raise ValueError(f"Unsupported operator role_level: {self.role_level}")


@dataclass(frozen=True)
class AclRule:
    """Explicit priority ACL rule controlling access to voltage levels."""

    rule_id: str
    role: str
    voltage_levels: tuple[str, ...]
    effect: str
    priority: int
    reason_code: str

    def __post_init__(self) -> None:
        if self.effect not in EFFECT_RANK:
            raise ValueError(f"Unsupported ACL effect: {self.effect}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AclRule":
        """Construct an AclRule from JSON policy configuration."""
        return cls(
            rule_id=str(data["rule_id"]),
            role=str(data["role"]),
            voltage_levels=tuple(str(v) for v in data.get("voltage_levels", ())),
            effect=str(data["effect"]).upper(),
            priority=int(data["priority"]),
            reason_code=str(data.get("reason_code", "ACL_POLICY")),
        )

    def sort_key(self) -> tuple[int, int, str]:
        """Deterministic total-order key: highest priority first, DENY beats ALLOW on tie."""
        return (-self.priority, -EFFECT_RANK[self.effect], self.rule_id)


@dataclass(frozen=True)
class AclClauseInput:
    """Minimal clause descriptor evaluated by the voltage ACL pruner."""

    rev_id: str
    clause_id: str
    voltage_level: str
    title: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AclClauseInput":
        """Build an AclClauseInput from a revision dictionary."""
        return cls(
            rev_id=str(data["rev_id"]),
            clause_id=str(data["clause_id"]),
            voltage_level=str(data["voltage_level"]),
            title=str(data.get("title", "")),
        )


@dataclass(frozen=True)
class AclDecision:
    """Deterministic access decision for one operator and one voltage level/clause."""

    rev_id: str
    voltage_level: str
    allowed: bool
    winning_rule_id: str
    reason_code: str
    matched_rule_ids: tuple[str, ...]
    conflict_detected: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize decision into JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class AclPruneReport:
    """Pre-scoring ACL pruning output with admitted IDs, blocked records, and cache status."""

    config_hash: str
    operator_id: str
    role_level: str
    admitted_rev_ids: tuple[str, ...]
    blocked_decisions: tuple[AclDecision, ...]
    admitted_decisions: tuple[AclDecision, ...]
    denied_query_voltages: tuple[str, ...] = field(default_factory=tuple)
    cache_hit: bool = False

    @property
    def all_denied(self) -> bool:
        """True when zero clauses remain admitted or all queried voltages are ACL-denied."""
        return len(self.admitted_rev_ids) == 0 or len(self.denied_query_voltages) > 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize full pruning report."""
        return {
            "config_hash": self.config_hash,
            "operator_id": self.operator_id,
            "role_level": self.role_level,
            "admitted_rev_ids": list(self.admitted_rev_ids),
            "blocked_decisions": [d.to_dict() for d in self.blocked_decisions],
            "admitted_decisions": [d.to_dict() for d in self.admitted_decisions],
            "denied_query_voltages": list(self.denied_query_voltages),
            "all_denied": self.all_denied,
            "cache_hit": self.cache_hit,
        }
