"""Data contracts for multi-turn traction substation dialog lexing and offset preservation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


ZERO_WIDTH_CHARS = frozenset({"\ufeff", "\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\u00ad"})

VOLTAGE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("110kV", "MAIN_110KV"),
    ("35kV", "AC_35KV"),
    ("27.5kV", "AC_27_5KV"),
    ("1500V", "DC_1500V"),
    ("400V", "GENERAL_AUX"),
)

ANAPHORIC_CUES: tuple[str, ...] = (
    "刚才那个",
    "刚才那台",
    "上一个",
    "该开关",
    "该断路器",
    "该主变",
    "那台主变",
    "那个开关",
    "同组馈线",
    "这台设备",
)

ACTION_VOCAB: tuple[str, ...] = (
    "热备用转冷备用",
    "冷备用转检修",
    "热备用",
    "冷备用",
    "分闸",
    "合闸",
    "倒母线",
    "验电",
    "挂接地线",
    "挂接地刀闸",
    "合接地刀闸",
    "拉开隔离刀闸",
    "退出备自投",
    "摇至试验位置",
    "停电",
    "送电",
    "核验",
)


@dataclass(frozen=True)
class DialogLexRequest:
    """Input multi-turn dialog payload for a traction power inspection query."""

    utterance: str
    history: tuple[str, ...] = ()
    operator_id: str = "OP-UNKNOWN"
    role_level: str = "TRAINEE_OBSERVER"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DialogLexRequest":
        """Validate and construct a DialogLexRequest from JSON payload."""
        utterance = str(data.get("utterance", ""))
        raw_history = data.get("history") or []
        history = tuple(str(item) for item in raw_history)
        return cls(
            utterance=utterance,
            history=history,
            operator_id=str(data.get("operator_id", "OP-UNKNOWN")),
            role_level=str(data.get("role_level", "TRAINEE_OBSERVER")),
        )


@dataclass(frozen=True)
class LexedSpan:
    """Extracted entity or action span with both character and UTF-8 byte offsets."""

    text: str
    raw_slice: str
    kind: str
    voltage_tag: str | None
    norm_start: int
    norm_end: int
    char_start: int
    char_end: int
    byte_start: int
    byte_end: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize span fields to a JSON-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class EntitySlot:
    """Equipment entity tracked across conversation turns for coreference resolution."""

    entity_id: str
    canonical_name: str
    voltage_tag: str | None
    equipment_type: str
    turn_index: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize tracked entity slot."""
        return asdict(self)


@dataclass(frozen=True)
class ResolvedReference:
    """Anaphoric expression resolved against prior conversation equipment entities."""

    mention_text: str
    raw_slice: str
    resolved_entity: str
    voltage_tag: str | None
    char_start: int
    char_end: int
    byte_start: int
    byte_end: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize resolved coreference span."""
        return asdict(self)


@dataclass(frozen=True)
class LexedTurnResult:
    """Complete lexed output including normalized query, offsets, and expanded retrieval text."""

    raw_utterance: str
    normalized_utterance: str
    expanded_query: str
    detected_voltages: tuple[str, ...]
    spans: tuple[LexedSpan, ...]
    resolved_references: tuple[ResolvedReference, ...]
    tracked_entities: tuple[EntitySlot, ...]
    tokens: tuple[str, ...]
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Convert lexing output to serializable JSON dictionary."""
        return {
            "raw_utterance": self.raw_utterance,
            "normalized_utterance": self.normalized_utterance,
            "expanded_query": self.expanded_query,
            "detected_voltages": list(self.detected_voltages),
            "spans": [s.to_dict() for s in self.spans],
            "resolved_references": [r.to_dict() for r in self.resolved_references],
            "tracked_entities": [e.to_dict() for e in self.tracked_entities],
            "tokens": list(self.tokens),
            "warnings": list(self.warnings),
        }
