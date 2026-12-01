"""Reject invalid detector windows at the release input boundary without a database."""

from pathlib import Path

import pytest

from src.tennis_scene.analytics.ingest.auto import (
    read_auto_identities,
    read_auto_release,
    read_settings,
)
from tests.support.tennis_scene.window_release import detector_window_release


@pytest.mark.parametrize(
    ("scene_version", "omit_feature_origin", "message"),
    [
        (1, False, "SceneResult v2 metadata"),
        (2, True, "component execution provenance"),
    ],
)
def test_detector_window_validates_scene_body_and_feature_provenance(
    tmp_path: Path,
    scene_version: int,
    omit_feature_origin: bool,
    message: str,
) -> None:
    root, pin, _, links, links_pin, settings = detector_window_release(
        tmp_path, scene_version=scene_version, omit_feature_origin=omit_feature_origin
    )
    with pytest.raises(ValueError, match=message):
        read_auto_release(
            root, pin, read_settings(settings), read_auto_identities(links, links_pin)
        )
