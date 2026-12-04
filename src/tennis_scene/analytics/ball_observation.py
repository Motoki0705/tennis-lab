"""Source pins for analytics records derived from replacement ball observations."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from io import BytesIO
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import sha256_value


def _npy_digest(array: NDArray[Any]) -> str:
    stream = BytesIO()
    np.save(stream, array, allow_pickle=False)
    return sha256(stream.getvalue()).hexdigest()


def ball_observation_pin(
    assembly_sha256: str,
    positions: NDArray[np.float32],
    valid: NDArray[np.bool_],
    estimated: NDArray[np.bool_] | None = None,
) -> dict[str, str]:
    pins = {
        "scene_assembly_sha256": assembly_sha256,
        "ball_3d_sha256": _npy_digest(positions),
        "ball_3d_valid_sha256": _npy_digest(valid),
    }
    if estimated is not None:
        pins["ball_3d_estimated_sha256"] = _npy_digest(estimated)
    return pins


def assembly_observation_pins(metadata: Mapping[str, Any]) -> dict[str, str]:
    """Retain the frozen assembly pin and derive a pin for any replacement ball data."""
    assembly = metadata["scene_assembly"]["sha256"]
    pins = {"scene_assembly_sha256": assembly}
    projection = metadata.get("ball_observation_projection")
    if projection is not None:
        required = ("scene_assembly_sha256", "ball_3d_sha256", "ball_3d_valid_sha256")
        optional = "ball_3d_estimated_sha256"
        if (
            not isinstance(projection, dict)
            or not set(required) <= projection.keys() <= {*required, optional}
            or projection["scene_assembly_sha256"] != assembly
        ):
            raise ValueError("Ball observation projection must cite the frozen scene assembly")
        content = b"analytics.ball_observation.v1\0" + b"".join(
            bytes.fromhex(sha256_value(projection[field], field))
            for field in (*required, optional)
            if field in projection
        )
        pins["ball_observation_sha256"] = sha256(content).hexdigest()
    return pins
