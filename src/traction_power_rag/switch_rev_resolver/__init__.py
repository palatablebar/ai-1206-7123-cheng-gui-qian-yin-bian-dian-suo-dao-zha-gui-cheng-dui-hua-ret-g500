"""Switching SOP revision graph and UTC validity resolver subpackage."""

from traction_power_rag.switch_rev_resolver.contracts import (
    OverlapConflict,
    RevisionCycleError,
    RevisionResolutionReport,
    SopRevisionNode,
)
from traction_power_rag.switch_rev_resolver.service import (
    SwitchRevResolverService,
    build_successor_index,
    parse_utc_timestamp,
    window_exclusion_reason,
)

__all__ = [
    "OverlapConflict",
    "RevisionCycleError",
    "RevisionResolutionReport",
    "SopRevisionNode",
    "SwitchRevResolverService",
    "build_successor_index",
    "parse_utc_timestamp",
    "window_exclusion_reason",
]
