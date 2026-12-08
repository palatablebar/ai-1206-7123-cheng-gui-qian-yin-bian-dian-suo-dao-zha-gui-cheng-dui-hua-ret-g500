"""Interlock precondition gating deciding whether admitted SOPs may issue checklists."""

from __future__ import annotations

from typing import Sequence

from traction_power_rag.interlock_precondition_gate.contracts import (
    PRECONDITION_ACL_DENIED,
    PRECONDITION_MISSING,
    PRECONDITION_NOT_EFFECTIVE,
    PRECONDITION_REVOKED,
    PRECONDITION_SATISFIED,
    PRECONDITION_SUPERSEDED,
    PreconditionCheck,
    PreconditionGateReport,
)
from traction_power_rag.switch_rev_resolver import (
    RevisionResolutionReport,
    SopRevisionNode,
)
from traction_power_rag.voltage_acl_pruner import VoltageAclPrunerService


# Map revision-resolution exclusion reasons onto precondition blocking reasons.
_EXCLUDED_REASON_MAP = {
    "REV_STATUS_REVOKED": PRECONDITION_REVOKED,
    "REV_STATUS_SUPERSEDED": PRECONDITION_SUPERSEDED,
    "NOT_YET_EFFECTIVE": PRECONDITION_NOT_EFFECTIVE,
    "EXPIRED_EFFECTIVE_WINDOW": PRECONDITION_NOT_EFFECTIVE,
    "EMPTY_EFFECTIVE_WINDOW": PRECONDITION_NOT_EFFECTIVE,
}


class InterlockPreconditionGateService:
    """Judges per admitted revision whether its interlock preconditions still hold.

    The gate is a pure, stateless join of the revision-resolution verdicts
    (currency of each precondition rule) and the voltage ACL lattice (whether the
    operator may view each precondition rule), so batch re-checks stay consistent
    and add only O(#requires edges) work per query.
    """

    def __init__(self, acl_pruner: VoltageAclPrunerService) -> None:
        self._acl_pruner = acl_pruner

    def evaluate(
        self,
        revisions: Sequence[SopRevisionNode],
        resolution: RevisionResolutionReport,
        admitted_rev_ids: Sequence[str],
        operator_role: str,
    ) -> PreconditionGateReport:
        """Evaluate interlock preconditions for every ACL-admitted revision.

        A dependent revision stays issuable only while every required precondition
        rule exists, is viewable by the operator, and remains the current edition
        (a pre-release successor that has not taken effect does not disturb it).
        """
        by_id = {r.rev_id: r for r in revisions}
        active_ids = {r.rev_id for r in resolution.active_revisions}
        excluded_reasons = {e.rev_id: e.reason_code for e in resolution.excluded_revisions}

        checks: list[PreconditionCheck] = []
        issuable: list[str] = []
        blocked: list[str] = []

        for rev_id in sorted(set(admitted_rev_ids)):
            node = by_id.get(rev_id)
            if node is None:
                continue
            node_ok = True
            for pre_id in dict.fromkeys(node.requires_rev_ids):
                pre = by_id.get(pre_id)
                if pre is None:
                    checks.append(
                        PreconditionCheck(rev_id, pre_id, False, PRECONDITION_MISSING)
                    )
                    node_ok = False
                    continue
                acl_decision = self._acl_pruner.evaluate_voltage(
                    operator_role, pre.voltage_level, rev_id=pre_id
                )
                if not acl_decision.allowed:
                    # Out-of-authority precondition: mask its id and content entirely.
                    checks.append(
                        PreconditionCheck(rev_id, None, False, PRECONDITION_ACL_DENIED, masked=True)
                    )
                    node_ok = False
                    continue
                if pre_id in active_ids:
                    checks.append(
                        PreconditionCheck(rev_id, pre_id, True, PRECONDITION_SATISFIED)
                    )
                    continue
                mapped = _EXCLUDED_REASON_MAP.get(
                    excluded_reasons.get(pre_id, ""), PRECONDITION_NOT_EFFECTIVE
                )
                checks.append(PreconditionCheck(rev_id, pre_id, False, mapped))
                node_ok = False
            if node_ok:
                issuable.append(rev_id)
            else:
                blocked.append(rev_id)

        return PreconditionGateReport(
            config_hash=resolution.config_hash,
            query_utc=resolution.query_utc,
            issuable_rev_ids=tuple(issuable),
            blocked_rev_ids=tuple(blocked),
            checks=tuple(checks),
        )
