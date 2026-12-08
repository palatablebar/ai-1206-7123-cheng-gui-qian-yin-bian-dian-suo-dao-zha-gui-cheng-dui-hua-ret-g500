"""Optimistic-locked SOP edition vault broadcasting config_hash invalidations."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from traction_power_rag.traction_edition_vault.contracts import (
    CacheInvalidationTarget,
    EditionMutationResult,
    EditionPublishRequest,
    EditionRevokeRequest,
    EditionVaultState,
)
from traction_power_rag.traction_wal_db import TractionWalDatabase


def _validate_iso_tz(ts: str) -> None:
    cleaned = ts[:-1] + "+00:00" if ts.endswith(("Z", "z")) else ts
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp requires explicit timezone offset: {ts}")


def _check_would_create_cycle(revisions: list[dict[str, Any]], new_rev: dict[str, Any]) -> None:
    """Verify adding new_rev cannot introduce a cycle in supersedes/requires edges."""
    all_revs = revisions + [new_rev]
    adj: dict[str, list[str]] = {}
    rev_ids = {r["rev_id"] for r in all_revs}
    for r in all_revs:
        edges: list[str] = []
        sup = r.get("supersedes_rev_id")
        if sup and sup in rev_ids:
            edges.append(sup)
        for req in r.get("requires_rev_ids") or ():
            if req in rev_ids:
                edges.append(req)
        if r["rev_id"] in edges:
            raise ValueError(f"Self-referential dependency rejected for {r['rev_id']}")
        adj[r["rev_id"]] = edges

    state: dict[str, int] = {}
    for start in sorted(adj):
        if state.get(start, 0) != 0:
            continue
        stack: list[tuple[str, int]] = [(start, 0)]
        state[start] = 1
        while stack:
            node, idx = stack[-1]
            nbrs = adj.get(node, [])
            if idx < len(nbrs):
                stack[-1] = (node, idx + 1)
                nxt = nbrs[idx]
                if state.get(nxt, 0) == 1:
                    raise ValueError(f"Cyclic revision dependency rejected involving {node} -> {nxt}")
                if state.get(nxt, 0) == 0:
                    state[nxt] = 1
                    stack.append((nxt, 0))
            else:
                state[node] = 2
                stack.pop()


class TractionEditionVaultService:
    """Manages versioned SOP editions in SQLite WAL and propagates cache invalidations."""

    def __init__(
        self,
        db: TractionWalDatabase,
        policy: dict[str, Any],
        seed_revisions: list[dict[str, Any]],
    ) -> None:
        self.db = db
        self._targets: dict[str, CacheInvalidationTarget] = {}
        self.db.bootstrap_if_empty(policy, seed_revisions)

    def register_invalidation_target(self, name: str, target: CacheInvalidationTarget) -> None:
        """Register a downstream cache subscriber (ACL pruner, rev resolver, cite ledger)."""
        self._targets[name] = target
        state = self.get_state()
        target.invalidate(state.config_hash)

    def broadcast_invalidation(self, new_config_hash: str) -> tuple[str, ...]:
        """Synchronously notify all downstream modules to drop stale cached artifacts."""
        notified: list[str] = []
        for name in sorted(self._targets):
            self._targets[name].invalidate(new_config_hash)
            notified.append(name)
        return tuple(notified)

    def get_state(self) -> EditionVaultState:
        """Read current active version, config_hash, revisions, and event history."""
        raw = self.db.read_state()
        return EditionVaultState(
            active_version=int(raw["active_version"]),
            config_hash=str(raw["config_hash"]),
            updated_at_utc=str(raw["updated_at_utc"]),
            policy=dict(raw["policy"]),
            revisions=tuple(raw["revisions"]),
            events=tuple(raw["events"]),
        )

    def publish_revision(self, request: EditionPublishRequest) -> EditionMutationResult:
        """Validate and atomically publish a new SOP revision, broadcasting invalidation."""
        _validate_iso_tz(request.effective_start_utc)
        if request.effective_end_utc is not None:
            _validate_iso_tz(request.effective_end_utc)
        current = self.get_state()
        new_rev_dict: dict[str, Any] = {
            "rev_id": request.rev_id,
            "clause_id": request.clause_id,
            "version_num": request.version_num,
            "title": request.title,
            "voltage_level": request.voltage_level,
            "equipment_code": request.equipment_code,
            "effective_start_utc": request.effective_start_utc,
            "effective_end_utc": request.effective_end_utc,
            "supersedes_rev_id": request.supersedes_rev_id,
            "requires_rev_ids": list(request.requires_rev_ids),
            "status": "ACTIVE",
            "content": request.content,
        }
        _check_would_create_cycle(list(current.revisions), new_rev_dict)

        result = self.db.apply_revision_mutation(
            expected_version=request.expected_version,
            event_type="PUBLISH",
            actor=request.actor,
            reason=request.reason,
            revision_payload=new_rev_dict,
        )
        notified = self.broadcast_invalidation(str(result["config_hash"]))
        return EditionMutationResult(
            event_type="PUBLISH",
            rev_id=request.rev_id,
            previous_version=int(result["previous_version"]),
            active_version=int(result["active_version"]),
            config_hash=str(result["config_hash"]),
            updated_at_utc=str(result["updated_at_utc"]),
            invalidated_targets=notified,
        )

    def revoke_revision(self, request: EditionRevokeRequest) -> EditionMutationResult:
        """Atomically revoke an obsolete or hazardous SOP revision and invalidate caches."""
        result = self.db.apply_revision_mutation(
            expected_version=request.expected_version,
            event_type="REVOKE",
            actor=request.actor,
            reason=request.reason,
            revoke_rev_id=request.rev_id,
        )
        notified = self.broadcast_invalidation(str(result["config_hash"]))
        return EditionMutationResult(
            event_type="REVOKE",
            rev_id=request.rev_id,
            previous_version=int(result["previous_version"]),
            active_version=int(result["active_version"]),
            config_hash=str(result["config_hash"]),
            updated_at_utc=str(result["updated_at_utc"]),
            invalidated_targets=notified,
        )
