"""Data contracts for optimistic-locked SOP edition publishing and cache invalidation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol


class CacheInvalidationTarget(Protocol):
    """Protocol implemented by downstream caches subscribing to config_hash updates."""

    def invalidate(self, new_config_hash: str) -> None:
        """Invalidate cached state bound to an outdated config_hash."""


@dataclass(frozen=True)
class EditionPublishRequest:
    """Payload to publish a new SOP revision under optimistic version control."""

    expected_version: int
    rev_id: str
    clause_id: str
    version_num: int
    title: str
    voltage_level: str
    equipment_code: str
    effective_start_utc: str
    effective_end_utc: str | None
    supersedes_rev_id: str | None
    requires_rev_ids: tuple[str, ...]
    content: str
    actor: str = "dispatch-admin"
    reason: str = "Publish updated switching SOP revision"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EditionPublishRequest":
        """Validate and parse publish payload from JSON dictionary."""
        required = (
            "expected_version",
            "rev_id",
            "clause_id",
            "version_num",
            "title",
            "voltage_level",
            "equipment_code",
            "effective_start_utc",
            "content",
        )
        missing = [k for k in required if k not in data or data[k] in (None, "")]
        if missing:
            raise ValueError(f"Missing required publish fields: {', '.join(missing)}")
        return cls(
            expected_version=int(data["expected_version"]),
            rev_id=str(data["rev_id"]).strip(),
            clause_id=str(data["clause_id"]).strip(),
            version_num=int(data["version_num"]),
            title=str(data["title"]).strip(),
            voltage_level=str(data["voltage_level"]).strip(),
            equipment_code=str(data["equipment_code"]).strip(),
            effective_start_utc=str(data["effective_start_utc"]).strip(),
            effective_end_utc=(
                str(data["effective_end_utc"]).strip()
                if data.get("effective_end_utc") is not None
                else None
            ),
            supersedes_rev_id=(
                str(data["supersedes_rev_id"]).strip()
                if data.get("supersedes_rev_id") is not None
                else None
            ),
            requires_rev_ids=tuple(str(x).strip() for x in (data.get("requires_rev_ids") or ())),
            content=str(data["content"]).strip(),
            actor=str(data.get("actor", "dispatch-admin")),
            reason=str(data.get("reason", "Publish updated switching SOP revision")),
        )


@dataclass(frozen=True)
class EditionRevokeRequest:
    """Payload to revoke an existing SOP revision under optimistic version control."""

    expected_version: int
    rev_id: str
    actor: str = "dispatch-admin"
    reason: str = "Revoke obsolete or unsafe switching SOP revision"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EditionRevokeRequest":
        """Validate and parse revoke payload from JSON dictionary."""
        if "expected_version" not in data or not data.get("rev_id"):
            raise ValueError("expected_version and rev_id are required for revoke")
        return cls(
            expected_version=int(data["expected_version"]),
            rev_id=str(data["rev_id"]).strip(),
            actor=str(data.get("actor", "dispatch-admin")),
            reason=str(data.get("reason", "Revoke obsolete or unsafe switching SOP revision")),
        )


@dataclass(frozen=True)
class EditionMutationResult:
    """Outcome of a committed edition publish/revoke and downstream invalidation broadcast."""

    event_type: str
    rev_id: str
    previous_version: int
    active_version: int
    config_hash: str
    updated_at_utc: str
    invalidated_targets: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize mutation outcome."""
        return asdict(self)


@dataclass(frozen=True)
class EditionVaultState:
    """Snapshot of the edition vault including version, config_hash, revisions, and audit log."""

    active_version: int
    config_hash: str
    updated_at_utc: str
    policy: dict[str, Any]
    revisions: tuple[dict[str, Any], ...]
    events: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize edition state snapshot."""
        return {
            "active_version": self.active_version,
            "config_hash": self.config_hash,
            "updated_at_utc": self.updated_at_utc,
            "policy": self.policy,
            "revisions": list(self.revisions),
            "events": list(self.events),
        }
