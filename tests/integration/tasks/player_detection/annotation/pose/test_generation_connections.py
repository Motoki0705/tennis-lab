from pathlib import Path

import pytest

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.player_detection.annotation.pose import generation
from tests.support.tasks.player_detection.annotation_cases.pose.generation_fixtures import (
    campaign_fixture,
    queue_fixture,
)
from tests.support.tasks.player_detection.pose_campaign import store as store


def test_tracking_requires_corrected_input_before_loading_models(
    store: BallDataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.submodules.models.dino import person_detector
    from src.submodules.models.vitpose import pose2d
    from src.tasks.player_association.appearance import encoders

    campaign = campaign_fixture(store, tmp_path)
    queue_fixture(monkeypatch)

    def forbidden(*args, **kwargs):
        pytest.fail("Missing corrected input must stop before model construction")

    monkeypatch.setattr(person_detector, "DinoPersonDetector", forbidden)
    monkeypatch.setattr(pose2d, "ViTPosePose2D", forbidden)
    monkeypatch.setattr(encoders, "ClipReIDEncoder", forbidden)
    with pytest.raises(ValueError, match="pinned corrected bbox input"):
        generation.generate_clip(campaign, 0)
