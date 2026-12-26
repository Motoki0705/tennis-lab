"""Record, beside scenes and checkpoints, what the PLCS ``position`` stands for.

The arrays do not show whether a label is the pelvis joint or another point of the
body, so the meaning is stored as metadata. The PLCS README defines the label and
says which older data differ.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Final

logger = logging.getLogger(__name__)

POSITION_TARGET_KEY: Final = "position_target"
PELVIS_POSITION_TARGET: Final = "smpl_pelvis_joint"


class PositionTargetError(ValueError):
    """Raised when training would mix position labels with different meanings."""


def records_pelvis_position(container: Mapping[str, object], *, artifact: str) -> bool:
    """Return whether the metadata states a pelvis label; ``False`` if it is silent."""
    if POSITION_TARGET_KEY not in container:
        return False
    if container[POSITION_TARGET_KEY] != PELVIS_POSITION_TARGET:
        raise PositionTargetError(
            f"{artifact} has an unknown {POSITION_TARGET_KEY}: "
            f"{container[POSITION_TARGET_KEY]!r}; expected {PELVIS_POSITION_TARGET!r}."
        )
    return True


def _unrecorded_message(artifact: str) -> str:
    return (
        f"{artifact} does not record {POSITION_TARGET_KEY!r}. Its positions may be the "
        "SMPL translation, about 24 cm away from the pelvis."
    )


def require_pelvis_position(container: Mapping[str, object], *, artifact: str) -> None:
    """Reject data and weights that training must not combine with pelvis labels."""
    if not records_pelvis_position(container, artifact=artifact):
        raise PositionTargetError(
            f"{_unrecorded_message(artifact)} Regenerate the dataset, or retrain the "
            "checkpoint on a regenerated one."
        )


def warn_unless_pelvis_position(
    container: Mapping[str, object], *, artifact: str
) -> bool:
    """Let old results be read, but say that their positions may mean something else."""
    recorded = records_pelvis_position(container, artifact=artifact)
    if not recorded:
        logger.warning(
            "%s Do not compare them with pelvis positions.",
            _unrecorded_message(artifact),
        )
    return recorded


__all__ = [
    "PELVIS_POSITION_TARGET",
    "POSITION_TARGET_KEY",
    "PositionTargetError",
    "records_pelvis_position",
    "require_pelvis_position",
    "warn_unless_pelvis_position",
]
