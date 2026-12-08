"""Relay grounding, temperature-scaled Softmax calibration, and free-energy abstention subpackage."""

from traction_power_rag.relay_ground_check.contracts import (
    GroundedCandidate,
    GroundingConfig,
    GroundingDecision,
    GroundingRequest,
    SentenceGrounding,
)
from traction_power_rag.relay_ground_check.service import (
    RelayGroundCheckService,
    compute_calibration_ece,
    shifted_temperature_softmax,
)

__all__ = [
    "GroundedCandidate",
    "GroundingConfig",
    "GroundingDecision",
    "GroundingRequest",
    "RelayGroundCheckService",
    "SentenceGrounding",
    "compute_calibration_ece",
    "shifted_temperature_softmax",
]
