"""Relay grounding, temperature-scaled Softmax calibration, and free-energy abstention subpackage."""

from traction_power_rag.relay_ground_check.contracts import (
    ABSTAIN_ACL_DENIED,
    ABSTAIN_INSUFFICIENT_EVIDENCE,
    ABSTAIN_PRECONDITION_BLOCKED,
    GroundedCandidate,
    GroundingConfig,
    GroundingDecision,
    GroundingRequest,
    SentenceGrounding,
)
from traction_power_rag.relay_ground_check.service import (
    RelayGroundCheckService,
    compose_precondition_block_message,
    compute_calibration_ece,
    shifted_temperature_softmax,
)

__all__ = [
    "ABSTAIN_ACL_DENIED",
    "ABSTAIN_INSUFFICIENT_EVIDENCE",
    "ABSTAIN_PRECONDITION_BLOCKED",
    "GroundedCandidate",
    "GroundingConfig",
    "GroundingDecision",
    "GroundingRequest",
    "RelayGroundCheckService",
    "SentenceGrounding",
    "compose_precondition_block_message",
    "compute_calibration_ece",
    "shifted_temperature_softmax",
]
