"""Loading a model must not count as work, and boxes must not count as frames."""

import pytest

from src.tasks.mono_scene_fm.allmatch import people_cost
from src.tasks.mono_scene_fm.allmatch.people_cost import STAGES, Result, costs, project

DETECTION, POSE, APPEARANCE = STAGES
FOUND = [
    Result(DETECTION, 100, 800, 1050.0),  # 40 s of loading, then 10 s
    Result(DETECTION, 100, 900, 1060.0),
    Result(DETECTION, 100, 100, 1070.0),
    Result(POSE, 100, 800, 1100.0),
    Result(POSE, 100, 900, 1109.0),
    Result(POSE, 100, 100, 1110.0),
    Result(APPEARANCE, 100, 800, 1130.0),
    Result(APPEARANCE, 100, 900, 1134.5),
    Result(APPEARANCE, 100, 100, 1135.0),
]


def test_costs_and_projection_by_hand(monkeypatch: pytest.MonkeyPatch) -> None:
    cost = costs(FOUND, started=1000.0)
    assert cost == pytest.approx(
        dict(
            detection_s_per_frame=0.1,
            pose_s_per_box=0.01,
            appearance_s_per_box=0.005,
            first_results_and_loading_s=50 + 30 + 20,
        )
    )
    monkeypatch.setattr(people_cost, "KNOWN_BOXES", {"match_002": 240_000})
    # 36 000 x 0.1 s, and 240 000 x 1.5 boxes x 0.015 s.
    assert project(cost, {"match_002": 36_000}, 1.5) == pytest.approx(
        {"match_002": 1.0 + 1.5}
    )


def test_one_camera_gives_no_cost() -> None:
    with pytest.raises(ValueError, match="two cameras"):
        costs(FOUND[::3], started=1000.0)
