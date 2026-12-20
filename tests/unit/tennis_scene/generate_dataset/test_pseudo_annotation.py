"""Publication of completion markers over the clip store's immutable scene export."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tennis_scene.generate_dataset.pseudo_annotation import (
    generate_pseudo_annotations,
)
from src.tennis_scene.schema import SceneResult
from src.utils.io import load_json
from tests.support.tennis_scene.generate_dataset.pseudo_annotation_fixtures import (
    IDENTITY,
    _clip,
    _publishing_runner,
)


def test_historical_marker_without_identity_is_never_silently_reused(
    structured_dataset: Path, valid_scene_result: SceneResult
) -> None:
    from src.utils.io import save_json_atomic
    save_json_atomic({"version": 1, "scene_result": "scene.npz"}, _clip(structured_dataset) / "scene/annotation.json")
    outcome = generate_pseudo_annotations(structured_dataset, _publishing_runner(valid_scene_result),
        pipeline_config_yaml="x: 1", publication_identity=IDENTITY)[0]
    assert outcome.status == "failed" and "use overwrite=true" in str(outcome.error)


@pytest.mark.parametrize("change,message", [
    (lambda s: setattr(s, "fps", 25.0), "fps 25.0 != 30.0"),
    (lambda s: s.metadata.update(pipeline_contract="legacy_stages"), "declared_components_v1"),
    (lambda s: setattr(s, "ball_3d", None), "Invalid v2 ball_3d"),
])
def test_contract_violation_records_failure_without_completion_marker(
    structured_dataset: Path, valid_scene_result: SceneResult, change, message: str
) -> None:
    change(valid_scene_result)
    outcomes = generate_pseudo_annotations(structured_dataset, lambda *_: valid_scene_result,
        pipeline_config_yaml="device: cpu\n", publication_identity=IDENTITY)
    assert outcomes[0].status == "failed" and message in str(outcomes[0].error)
    annotations = _clip(structured_dataset) / "scene"
    assert not (annotations / "annotation.json").exists()
    assert message in load_json(annotations / "failure.json")["error"]
