import pytest
from omegaconf import OmegaConf

from src.tennis_scene.configuration.human_annotation import (
    parse_human_annotation_config,
)
from tests.unit.tennis_scene.test_configuration import _human_annotation_config


@pytest.fixture
def runtime(tmp_path):
    value = parse_human_annotation_config(OmegaConf.create(_human_annotation_config(tmp_path)))
    assert value.video_paths is not None
    for path in value.video_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return value
