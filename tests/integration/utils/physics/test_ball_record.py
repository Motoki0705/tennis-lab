from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.utils.physics.ball.record import (
    BallPhysicsRecord,
    record_keys,
)
from tests.support.physics.ball_record import simulated_record


def test_npz_round_trip_is_exact(tmp_path: Path) -> None:
    _, record = simulated_record(24, hits=(41,))
    path = tmp_path / "record.npz"
    arrays: dict[str, Any] = {"other": np.zeros(2), **record.to_arrays()}
    np.savez(path, **arrays)
    with np.load(path, allow_pickle=False) as payload:
        loaded = BallPhysicsRecord.from_arrays(
            {key: payload[key] for key in record_keys()}
        )
    assert loaded.surface == record.surface and loaded.dt == record.dt
    for name in ("velocity", "event_step", "event_spin_after", "wind"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(record, name))
