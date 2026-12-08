"""Tarjan cycle detection and UTC half-open effective window resolver for SOP revisions."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Sequence

from traction_power_rag.switch_rev_resolver.contracts import (
    ExcludedRevisionRecord,
    OverlapConflict,
    RevisionCycleError,
    RevisionResolutionReport,
    SopRevisionNode,
)


def parse_utc_timestamp(ts_str: str) -> datetime:
    """Parse an ISO-8601 timestamp with explicit timezone offset and convert to UTC."""
    cleaned = ts_str.strip()
    if cleaned.endswith("Z") or cleaned.endswith("z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp must include explicit timezone offset: {ts_str}")
    return dt.astimezone(timezone.utc)


def format_utc_timestamp(dt: datetime) -> str:
    """Format a UTC datetime into canonical Z-suffixed ISO string."""
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def window_exclusion_reason(rev: SopRevisionNode, query_dt: datetime) -> str | None:
    """Return the exclusion reason when rev's half-open window misses query_dt, else None."""
    start_dt = parse_utc_timestamp(rev.effective_start_utc)
    end_dt = parse_utc_timestamp(rev.effective_end_utc) if rev.effective_end_utc else None
    if end_dt is not None and end_dt <= start_dt:
        return "EMPTY_EFFECTIVE_WINDOW"
    if query_dt < start_dt:
        return "NOT_YET_EFFECTIVE"
    if end_dt is not None and query_dt >= end_dt:
        return "EXPIRED_EFFECTIVE_WINDOW"
    return None


def build_successor_index(revisions: Sequence[SopRevisionNode]) -> dict[str, list[SopRevisionNode]]:
    """Map each superseded rev_id to the revisions claiming to supersede it."""
    index: dict[str, list[SopRevisionNode]] = {}
    for rev in revisions:
        if rev.supersedes_rev_id:
            index.setdefault(rev.supersedes_rev_id, []).append(rev)
    return index


class SwitchRevResolverService:
    """Resolves valid, acyclic, in-window SOP revisions with config_hash caching."""

    def __init__(self, config_hash: str = "bootstrap") -> None:
        self._config_hash = config_hash
        self._cache: dict[tuple[str, str, str], RevisionResolutionReport] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.invalidation_count = 0

    @property
    def config_hash(self) -> str:
        """Return active config_hash bound to the resolver cache."""
        return self._config_hash

    def invalidate(self, new_config_hash: str) -> None:
        """Invalidate cached resolution states when SOP editions mutate."""
        if new_config_hash != self._config_hash or self._cache:
            self._cache.clear()
            self.invalidation_count += 1
        self._config_hash = new_config_hash

    def validate_dag(self, revisions: Sequence[SopRevisionNode]) -> tuple[str, ...]:
        """Run iterative Tarjan SCC + cycle path extraction; raise RevisionCycleError on any cycle."""
        nodes = {r.rev_id: r for r in revisions}
        adj: dict[str, list[str]] = {rev_id: [] for rev_id in sorted(nodes)}
        for rev in revisions:
            deps: list[str] = []
            if rev.supersedes_rev_id and rev.supersedes_rev_id in nodes:
                deps.append(rev.supersedes_rev_id)
            for req in rev.requires_rev_ids:
                if req in nodes:
                    deps.append(req)
            adj[rev.rev_id] = sorted(set(deps))
            if rev.rev_id in adj[rev.rev_id]:
                raise RevisionCycleError((rev.rev_id, rev.rev_id))

        index_counter = 0
        indices: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        on_stack: set[str] = set()
        tarjan_stack: list[str] = []
        sccs: list[list[str]] = []

        for root_id in sorted(nodes):
            if root_id in indices:
                continue
            call_stack: list[tuple[str, int]] = [(root_id, 0)]
            indices[root_id] = index_counter
            lowlink[root_id] = index_counter
            index_counter += 1
            tarjan_stack.append(root_id)
            on_stack.add(root_id)

            while call_stack:
                v, edge_idx = call_stack[-1]
                neighbors = adj[v]
                if edge_idx < len(neighbors):
                    call_stack[-1] = (v, edge_idx + 1)
                    w = neighbors[edge_idx]
                    if w not in indices:
                        indices[w] = index_counter
                        lowlink[w] = index_counter
                        index_counter += 1
                        tarjan_stack.append(w)
                        on_stack.add(w)
                        call_stack.append((w, 0))
                    elif w in on_stack:
                        if indices[w] < lowlink[v]:
                            lowlink[v] = indices[w]
                else:
                    call_stack.pop()
                    if call_stack:
                        parent = call_stack[-1][0]
                        if lowlink[v] < lowlink[parent]:
                            lowlink[parent] = lowlink[v]
                    if lowlink[v] == indices[v]:
                        comp: list[str] = []
                        while True:
                            w = tarjan_stack.pop()
                            on_stack.remove(w)
                            comp.append(w)
                            if w == v:
                                break
                        sccs.append(comp)

        for comp in sccs:
            if len(comp) >= 2:
                cycle = self._extract_cycle_path(comp, adj)
                raise RevisionCycleError(cycle)

        topo: list[str] = []
        for comp in sccs:
            topo.extend(comp)
        return tuple(topo)

    @staticmethod
    def _extract_cycle_path(comp: Sequence[str], adj: dict[str, list[str]]) -> tuple[str, ...]:
        comp_set = set(comp)
        start = sorted(comp)[0]
        stack: list[str] = [start]
        path_idx: dict[str, int] = {start: 0}
        visited: set[str] = set()
        dfs = [(start, 0)]
        while dfs:
            u, idx = dfs[-1]
            nbrs = [w for w in adj[u] if w in comp_set]
            if idx < len(nbrs):
                dfs[-1] = (u, idx + 1)
                w = nbrs[idx]
                if w in path_idx:
                    return tuple(stack[path_idx[w] :] + [w])
                if w not in visited:
                    path_idx[w] = len(stack)
                    stack.append(w)
                    dfs.append((w, 0))
            else:
                dfs.pop()
                visited.add(u)
                stack.pop()
                path_idx.pop(u, None)
        return tuple(sorted(comp) + [sorted(comp)[0]])

    def detect_window_overlaps(self, revisions: Sequence[SopRevisionNode]) -> tuple[OverlapConflict, ...]:
        """Detect overlapping half-open effective intervals among non-revoked revisions of a clause."""
        by_clause: dict[str, list[tuple[SopRevisionNode, datetime, datetime | None]]] = {}
        for rev in revisions:
            if rev.status in {"REVOKED", "SUPERSEDED"}:
                continue
            start_dt = parse_utc_timestamp(rev.effective_start_utc)
            end_dt = parse_utc_timestamp(rev.effective_end_utc) if rev.effective_end_utc else None
            if end_dt is not None and end_dt <= start_dt:
                continue
            by_clause.setdefault(rev.clause_id, []).append((rev, start_dt, end_dt))

        conflicts: list[OverlapConflict] = []
        for clause_id, items in sorted(by_clause.items()):
            items.sort(key=lambda item: (item[1], item[0].rev_id))
            for i in range(len(items)):
                rev_a, sa, ea = items[i]
                for j in range(i + 1, len(items)):
                    rev_b, sb, eb = items[j]
                    cond_ab = ea is None or sb < ea
                    cond_ba = eb is None or sa < eb
                    if cond_ab and cond_ba:
                        ov_start = max(sa, sb)
                        if ea is None and eb is None:
                            ov_end = None
                        elif ea is None:
                            ov_end = eb
                        elif eb is None:
                            ov_end = ea
                        else:
                            ov_end = min(ea, eb)
                        conflicts.append(
                            OverlapConflict(
                                clause_id=clause_id,
                                rev_id_a=rev_a.rev_id,
                                rev_id_b=rev_b.rev_id,
                                overlap_start_utc=format_utc_timestamp(ov_start),
                                overlap_end_utc=format_utc_timestamp(ov_end) if ov_end else None,
                            )
                        )
        return tuple(conflicts)

    def resolve_active(
        self,
        revisions: Sequence[SopRevisionNode],
        query_utc: str,
        config_hash: str | None = None,
    ) -> RevisionResolutionReport:
        """Validate DAG, prune revoked/superseded/out-of-window revisions, and return active nodes."""
        effective_hash = config_hash or self._config_hash
        if effective_hash != self._config_hash:
            self.invalidate(effective_hash)

        query_dt = parse_utc_timestamp(query_utc)
        norm_query_utc = format_utc_timestamp(query_dt)
        rev_sig = self._revisions_signature(revisions)
        cache_key = (effective_hash, norm_query_utc, rev_sig)

        cached = self._cache.get(cache_key)
        if cached is not None:
            self.cache_hits += 1
            return RevisionResolutionReport(
                config_hash=cached.config_hash,
                query_utc=cached.query_utc,
                active_revisions=cached.active_revisions,
                excluded_revisions=cached.excluded_revisions,
                overlap_conflicts=cached.overlap_conflicts,
                topological_order=cached.topological_order,
                cache_hit=True,
            )

        self.cache_misses += 1
        topo_order = self.validate_dag(revisions)
        overlaps = self.detect_window_overlaps(revisions)

        successors_by_target = build_successor_index(revisions)

        active: list[SopRevisionNode] = []
        excluded: list[ExcludedRevisionRecord] = []

        for rev in sorted(revisions, key=lambda r: (r.clause_id, -r.version_num, r.rev_id)):
            if rev.status == "REVOKED":
                excluded.append(ExcludedRevisionRecord(rev.rev_id, rev.clause_id, "REV_STATUS_REVOKED"))
                continue
            successors = successors_by_target.get(rev.rev_id, ())
            # A superseding pre-release that is not yet effective does not knock out the
            # current edition: the predecessor stays retrievable while its own window holds.
            if any(s.status == "ACTIVE" and window_exclusion_reason(s, query_dt) is None for s in successors):
                excluded.append(ExcludedRevisionRecord(rev.rev_id, rev.clause_id, "REV_STATUS_SUPERSEDED"))
                continue
            if rev.status == "SUPERSEDED" and not successors:
                excluded.append(ExcludedRevisionRecord(rev.rev_id, rev.clause_id, "REV_STATUS_SUPERSEDED"))
                continue
            window_reason = window_exclusion_reason(rev, query_dt)
            if window_reason is not None:
                excluded.append(ExcludedRevisionRecord(rev.rev_id, rev.clause_id, window_reason))
                continue
            active.append(rev)

        report = RevisionResolutionReport(
            config_hash=effective_hash,
            query_utc=norm_query_utc,
            active_revisions=tuple(active),
            excluded_revisions=tuple(excluded),
            overlap_conflicts=overlaps,
            topological_order=topo_order,
            cache_hit=False,
        )
        self._cache[cache_key] = report
        return report

    @staticmethod
    def _revisions_signature(revisions: Sequence[SopRevisionNode]) -> str:
        items = sorted(
            (
                r.rev_id,
                r.status,
                r.effective_start_utc,
                r.effective_end_utc or "",
                r.supersedes_rev_id or "",
                ",".join(r.requires_rev_ids),
            )
            for r in revisions
        )
        raw = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
