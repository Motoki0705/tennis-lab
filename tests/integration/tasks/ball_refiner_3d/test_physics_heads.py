from __future__ import annotations

import numpy as np
import pytest
import torch

from src.tasks.ball_refiner_3d.inference.clip import predict_normalized
from src.tasks.ball_refiner_3d.inference.segmentation import predicted_segments
from src.tasks.ball_refiner_3d.model_io.checkpoint import checkpoint_flight_clock
from src.tasks.ball_refiner_3d.physics.reconstruction import (
    integrate_segments,
)
from src.tasks.ball_refiner_3d.physics.targets import (
    FlightClock,
)
from tests.support.physics.ball_record import simulated_record
from tests.support.tasks.ball_refiner_3d.physics_heads_fixtures import _model


def test_whole_clip_physics_prediction_uses_given_or_predicted_segments() -> None:
    positions, record = simulated_record(40, output_fps=60, sim_fps=240, hits=(60,))
    clock = FlightClock.of([record])
    model = _model().eval()
    coordinates = torch.from_numpy(positions / [10, 20, 5]).float()[None]
    missing = torch.zeros(1, 40, dtype=torch.bool)
    with pytest.raises(ValueError, match="flight clock"):
        predict_normalized(
            model, coordinates, missing, batch_size=1, seed=0, clock=None
        )
    truth = torch.from_numpy(record.frame_segment())[None]
    given = predict_normalized(
        model, coordinates, missing, batch_size=1, seed=0, clock=clock, segment=truth
    )
    assert torch.equal(given.physics.segment, truth)
    expected = integrate_segments(
        given.physics.segment_states, given.physics.field, truth, clock
    ) / torch.tensor([10.0, 20.0, 5.0])
    torch.testing.assert_close(given.physics.integrated, expected)
    predicted = predict_normalized(
        model, coordinates, missing, batch_size=1, seed=0, clock=clock
    )
    labels = predicted_segments(predicted.event_probability[0].numpy())
    np.testing.assert_array_equal(predicted.physics.segment[0].numpy(), labels)
    torch.testing.assert_close(
        predicted.physics.surface_probability.sum(dim=-1), torch.ones(1)
    )


def test_physics_checkpoint_requires_a_flight_clock() -> None:
    with pytest.raises(ValueError, match="no flight clock"):
        checkpoint_flight_clock({"schema": "ball_refiner_3d.events.v3"})
