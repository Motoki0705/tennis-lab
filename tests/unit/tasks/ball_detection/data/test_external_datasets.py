"""External datasets in the teacher: explicit pseudo-label decision, masked unknowns, identity.

Both training entries reading real windows are in
``tests/integration/tasks/ball_detection/test_external_windows.py``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.tasks.ball_detection.data.datasets.observations import scored
from src.tasks.ball_detection.data.datasets.reader import (
    BallSample,
    CameraClip,
    open_dataset,
)
from src.tasks.ball_detection.data.selection import (
    DatasetSpec,
    Selection,
    TrainingInputs,
)
from src.tasks.ball_detection.data.teacher import teacher
from tests.support.tasks.ball_detection.external_sources import build_external

EXTERNAL = ("tta", "tthq", "ball_yolo", "latte_mv")
KWARGS = dict(entry="convnext", policy="observed_only", endpoints=False)


@pytest.fixture(scope="module")
def external_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Every tiny external dataset, generated once and only read by these tests."""
    root: Path = tmp_path_factory.mktemp("external")
    for name in EXTERNAL:
        build_external(root, name)
    return root


def _clip(root: Path, name: str, clip_id: str) -> CameraClip:
    return open_dataset(root / "ball_detection" / name).read_clip(clip_id)


def _spec(name: str) -> dict[str, str]:
    spec = {"name": name, "root": f"ball_detection/{name}"}
    return {**spec, "pseudo_labels": "positive"} if name == "latte_mv" else spec


def test_only_an_explicit_positive_uses_latte_mv_pseudo_labels(external_root: Path) -> None:
    with pytest.raises(ValidationError, match="latte_mv needs pseudo_labels: positive"):
        DatasetSpec(name="latte_mv", root="ball_detection/latte_mv")
    # LATTE-MV has no other supervision: masking it would leave nothing to train or evaluate.
    with pytest.raises(ValidationError, match="leave latte_mv out of data.datasets"):
        DatasetSpec(name="latte_mv", root="ball_detection/latte_mv", pseudo_labels="masked")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="pseudo_labels"):
        DatasetSpec(name="tta", root="ball_detection/tta", pseudo_labels="positive")
    sample = _clip(external_root, "latte_mv", "latte_mv/match1/match1_3/000000-000003")[1]
    # The teacher API refuses anything but positive, including a typo, instead of using it.
    for value in (None, "masked", "mask"):
        with pytest.raises(ValueError, match="pseudo_labels='positive'"):
            teacher(sample, **KWARGS, pseudo_labels=value)  # type: ignore[arg-type]
    positive = teacher(sample, **KWARGS, pseudo_labels="positive")  # type: ignore[arg-type]
    # Frame 1 lies on the last pixel centre (x = 63 of 64), still inside the image.
    assert positive.heatmap == "positive" and positive.observed_xy == (63.0, 21.0)
    # The decision applies in every split: test frames are references too.
    held_out = teacher(replace(sample, split="test"), **KWARGS, pseudo_labels="positive")  # type: ignore[arg-type]
    assert held_out.observed_xy == (63.0, 21.0)
    tta = _clip(external_root, "tta", "tta/train_a/000000-000007")[1]
    with pytest.raises(ValueError, match="LATTE-MV"):
        teacher(tta, **KWARGS, pseudo_labels="positive")  # type: ignore[arg-type]


@pytest.mark.parametrize("entry", ["convnext", "temporal"])
def test_unknown_or_unidentified_balls_are_masked_never_negative(
    external_root: Path, entry: str
) -> None:
    def label(sample: BallSample, policy: str = "observed_only") -> str:
        pseudo = "positive" if sample.dataset == "latte_mv" else None
        heatmap: str = teacher(
            sample, entry=entry, policy=policy, endpoints=False, pseudo_labels=pseudo  # type: ignore[arg-type]
        ).heatmap
        return heatmap

    for name in EXTERNAL:
        dataset = open_dataset(external_root / "ball_detection" / name)
        empty = [s for c in dataset.clips for s in dataset.read_clip(c.clip_id) if not s.balls]
        assert empty and {label(s) for s in empty} == {"masked"}
    tta = _clip(external_root, "tta", "tta/train_a/000000-000007")
    # V1, V2 (occluded but observed), V3 (estimate), V0 (unresolved).
    assert [label(tta[i]) for i in (1, 2, 3, 4)] == ["positive", "positive", "masked", "masked"]
    assert label(tta[3], "located") == "positive" and label(tta[4], "located") == "masked"
    yolo = _clip(external_root, "ball_yolo", "ball_yolo/tennis/rally/part2/000000-000004")
    assert len(yolo[2].balls) == 2 and label(yolo[2], "located") == "masked"
    assert label(yolo[1]) == "positive"
    # Review and statistics share the rule: unidentified boxes are a reference, not scored.
    assert not scored(yolo[2]) and scored(yolo[1])
    tthq = _clip(external_root, "tthq", "tthq/01/000010-000016")
    assert [label(tthq[i]) for i in (2, 3, 4)] == ["positive", "masked", "masked"]
    # A dataset without an empty-frame rule fails instead of guessing.
    bogus = replace(tta[1], dataset="bogus", balls=())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty-frame rule"):
        label(bogus)


def test_recorded_selection_names_pseudo_labels_only_where_decided(external_root: Path) -> None:
    # Existing runs recorded these exact keys; resuming them must see the same identity.
    web = DatasetSpec(name="web", root="ball_detection/web")
    assert web.model_dump(mode="json") == {
        "name": "web",
        "root": "ball_detection/web",
        "recording_kinds": None,
        "recording_ids": None,
        "clip_ids": None,
        "clip_limit": None,
    }
    # Dumps that already leave unset or None fields out keep working.
    assert web.model_dump(exclude_none=True) == {"name": "web", "root": "ball_detection/web"}
    assert web.model_dump(exclude_unset=True) == {"name": "web", "root": "ball_detection/web"}
    selection = Selection.model_validate(
        dict(datasets=[_spec("latte_mv"), _spec("tta")], teacher="observed_only", source_weights=None)
    )
    inputs = TrainingInputs(selection, external_root.joinpath)
    snapshot = inputs.snapshot()
    assert snapshot["selection"]["datasets"][0]["pseudo_labels"] == "positive"
    reopened = TrainingInputs.reopen(snapshot)
    assert {c.pseudo_labels for c in reopened.clips.values()} == {"positive", None}
