"""Unit tests for switch_rev_resolver."""

from __future__ import annotations

import unittest

from traction_power_rag.switch_rev_resolver import (
    RevisionCycleError,
    SopRevisionNode,
    SwitchRevResolverService,
    parse_utc_timestamp,
)


def _make_node(
    rev_id: str,
    clause_id: str = "CL-35KV",
    version_num: int = 1,
    start: str = "2026-01-01T00:00:00Z",
    end: str | None = "2027-01-01T00:00:00Z",
    supersedes: str | None = None,
    requires: tuple[str, ...] = (),
    status: str = "ACTIVE",
) -> SopRevisionNode:
    return SopRevisionNode(
        rev_id=rev_id,
        clause_id=clause_id,
        version_num=version_num,
        title=f"Title {rev_id}",
        voltage_level="AC_35KV",
        equipment_code="35kV母联",
        effective_start_utc=start,
        effective_end_utc=end,
        supersedes_rev_id=supersedes,
        requires_rev_ids=requires,
        status=status,
        content=f"Content for {rev_id}",
    )


class TestSwitchRevResolver(unittest.TestCase):
    def setUp(self) -> None:
        self.service = SwitchRevResolverService(config_hash="cfg-rev-1")

    def test_tarjan_rejects_three_node_directed_cycle_with_cycle_path(self) -> None:
        nodes = [
            _make_node("REV-A", requires=("REV-B",)),
            _make_node("REV-B", requires=("REV-C",)),
            _make_node("REV-C", requires=("REV-A",)),
        ]
        with self.assertRaises(RevisionCycleError) as ctx:
            self.service.resolve_active(nodes, "2026-06-01T00:00:00Z")
        self.assertGreaterEqual(len(ctx.exception.cycle_path), 4)
        self.assertEqual(ctx.exception.cycle_path[0], ctx.exception.cycle_path[-1])

    def test_tarjan_rejects_self_referential_revision(self) -> None:
        nodes = [_make_node("REV-SELF", supersedes="REV-SELF")]
        with self.assertRaises(RevisionCycleError) as ctx:
            self.service.validate_dag(nodes)
        self.assertEqual(ctx.exception.cycle_path, ("REV-SELF", "REV-SELF"))

    def test_half_open_window_boundary_switches_cleanly_at_exact_transition(self) -> None:
        old_rev = _make_node(
            "REV-OLD",
            version_num=1,
            start="2026-01-01T00:00:00Z",
            end="2026-06-01T00:00:00Z",
        )
        new_rev = _make_node(
            "REV-NEW",
            version_num=2,
            start="2026-06-01T00:00:00Z",
            end="2026-12-01T00:00:00Z",
        )
        # Just before boundary: old active
        r_before = self.service.resolve_active([old_rev, new_rev], "2026-05-31T23:59:59Z")
        self.assertEqual([r.rev_id for r in r_before.active_revisions], ["REV-OLD"])

        # At exact transition instant: [start, end) excludes old and includes new
        r_exact = self.service.resolve_active([old_rev, new_rev], "2026-06-01T00:00:00Z")
        self.assertEqual([r.rev_id for r in r_exact.active_revisions], ["REV-NEW"])

        # Same instant written in +08:00 timezone resolves identically
        r_tz = self.service.resolve_active([old_rev, new_rev], "2026-06-01T08:00:00+08:00")
        self.assertEqual([r.rev_id for r in r_tz.active_revisions], ["REV-NEW"])

    def test_overlapping_active_windows_are_detected_and_reported(self) -> None:
        rev_a = _make_node("REV-OV-A", start="2026-05-01T00:00:00+08:00", end="2026-07-01T00:00:00+08:00")
        rev_b = _make_node("REV-OV-B", version_num=2, start="2026-06-01T00:00:00Z", end="2026-08-01T00:00:00Z")
        report = self.service.resolve_active([rev_a, rev_b], "2026-06-15T00:00:00Z")
        self.assertEqual(len(report.overlap_conflicts), 1)
        self.assertEqual(report.overlap_conflicts[0].clause_id, "CL-35KV")

    def test_revoked_and_superseded_revisions_are_excluded(self) -> None:
        rev_1 = _make_node("REV-1", version_num=1, status="ACTIVE")
        rev_2 = _make_node("REV-2", version_num=2, supersedes="REV-1", status="ACTIVE")
        rev_3 = _make_node("REV-3", clause_id="CL-1500V", version_num=1, status="REVOKED")
        report = self.service.resolve_active([rev_1, rev_2, rev_3], "2026-06-15T00:00:00Z")
        self.assertEqual([r.rev_id for r in report.active_revisions], ["REV-2"])
        excluded_reasons = {e.rev_id: e.reason_code for e in report.excluded_revisions}
        self.assertEqual(excluded_reasons["REV-1"], "REV_STATUS_SUPERSEDED")
        self.assertEqual(excluded_reasons["REV-3"], "REV_STATUS_REVOKED")

    def test_timezone_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_utc_timestamp("2026-06-15T08:00:00")
