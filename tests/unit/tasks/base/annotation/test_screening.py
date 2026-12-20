from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.screening.contracts import (
    ClipDecision,
    Interval,
    ScreeningPolicy,
)
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)


@pytest.mark.parametrize(
    "in_play",
    [
        (Interval(start=0.8, stop=8.300000001),),
        (Interval(start=0.8, stop=4.3), Interval(start=4.8, stop=8.800000001)),
    ],
)
def test_play_just_over_half_is_accepted_without_rounding(
    in_play: tuple[Interval, ...],
) -> None:
    clip = ClipDecision(
        start=0.0,
        stop=15.0,
        normal_speed=True,
        in_play=in_play,
        reason="synthetic strict boundary test",
        evidence_images=("fixture.jpg",),
    )
    clip.validate_policy(ScreeningPolicy())


def test_cli_boundary_rejects_relative_and_external_request_paths(
    tmp_path: Path,
) -> None:
    from src.tasks.base.annotation.screening.__main__ import PATH_BOUNDARY
    from src.utils.configuration import PathContractError

    layout = AnnotationLayout.testing(tmp_path / "annotation")
    request = layout.path("campaigns", "fixture", "request.json")
    request.parent.mkdir(parents=True)
    request.write_text("{}")
    resolved = PATH_BOUNDARY.validate({"request": request}, resolver=layout.resolver)
    assert resolved.declared("request").path == request
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    for candidate in (Path("relative.json"), outside):
        with pytest.raises(PathContractError):
            PATH_BOUNDARY.validate({"request": candidate}, resolver=layout.resolver)


@pytest.mark.parametrize(
    ("speed", "stop", "message"),
    [(True, 7.5, "strictly more"), (False, 8.0, "slow-motion")],
)
def test_half_play_or_replay_cannot_qualify_as_normal_speed(
    speed: bool, stop: float, message: str
) -> None:
    clip = ClipDecision(
        start=0.0, stop=15.0, normal_speed=speed,
        in_play=(Interval(start=0.0, stop=stop),), reason="test", evidence_images=("a.jpg",),
    )
    with pytest.raises(ValueError, match=message):
        clip.validate_policy(ScreeningPolicy())
