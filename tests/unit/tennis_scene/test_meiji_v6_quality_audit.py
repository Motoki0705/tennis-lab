"""Check the denominators and the rendered body front used by the V6 audit."""

from __future__ import annotations

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from src.tennis_scene.meiji_v6.inputs import sha256_file
from src.tennis_scene.schema import SceneResult
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

RUN = PROJECT_ROOT / "knowledge/runs/run-i3113-meiji-v6-quality-audit"


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.syspath_prepend(str(RUN))
    monkeypatch.setattr("sys.dont_write_bytecode", True)
    return run_path(str(RUN / "audit.py"))


def test_v6_four_measured_reports_native_and_confirmed_2d_denominators(
    audit: dict[str, Any], tmp_path: Path
) -> None:
    clip = "video_000/clip_013"
    people = ["a", "b", "c", "d"]
    labels = tmp_path / "clip_013.json"
    write_json_atomic(
        labels,
        {
            "clip_id": clip,
            "version": 1,
            "candidate_sha256": "a" * 64,
            "players": people,
            "frames": [
                {"frame": i, "present": people, "confirmed_2d_presence": people}
                for i in (0, 2)
            ],
        },
    )
    reviewed, confirmed = audit["confirmed_2d_frames"](
        labels,
        {
            "ground_truth_sha256": sha256_file(labels),
            "frames": 2,
            "all_four_2d_present": 2,
        },
        clip,
        "a" * 64,
        3,
    )
    assert reviewed == 2
    occupancy = run_path(str(audit["TRACKING_RUN"] / "benchmark.py"))["occupancy"]
    tracks = SimpleNamespace(
        frame_offsets=np.arange(0, 13, 4),
        track_ids=np.tile([1, 2, 3, 4], 3),
        selection=SimpleNamespace(selected_track_ids=(1, 2, 3, 4)),
        observed=np.array([True] * 11 + [False]),
    )
    assert audit["measured_four"](tracks, occupancy, 3, confirmed) == {
        "all": {"count": 2, "denominator": 3, "rate": 2 / 3},
        "four_confirmed_in_2d": {"count": 1, "denominator": 2, "rate": 1 / 2},
    }
    assert audit["measured_four"](tracks, occupancy, 3, np.empty(0, np.int64))[
        "four_confirmed_in_2d"
    ] == {"count": 0, "denominator": 0, "rate": None}


def test_v6_flip_proxy_wraps_angles_and_excludes_missing_pairs(
    audit: dict[str, Any],
) -> None:
    heading = np.deg2rad([[179, -179, 0, np.nan, 170]])
    assert audit["body_flips"](heading) == {"count": 1, "denominator": 2, "rate": 0.5}
    assert audit["missing_gaps"](
        np.array([True, True, False, True, False, True, True])
    ) == {1: 1, 2: 2}


def test_v6_comparison_arrow_decodes_upright_front_and_skips_invalid(
    audit: dict[str, Any],
) -> None:
    renderer = run_path(str(RUN / "render_comparison.py"))
    scene = cast(
        SceneResult,
        SimpleNamespace(
            player_valid=np.array([[True], [True]]),
            player_heading_valid=np.array([[True], [True]]),
            player_smpl_valid=np.array([[True], [False]]),
            player_yaw=np.zeros((2, 1)),
            smpl_global_orient=np.zeros((2, 1, 3)),
        ),
    )
    heading = audit["body_heading"](scene)
    tips, valid = renderer["body_arrow_tips"](np.zeros((2, 3)), heading[:, 0])
    np.testing.assert_array_equal(valid, [True, False])
    np.testing.assert_allclose(tips[0], [0.0, -0.65, 0.0], atol=1e-12)
    np.testing.assert_array_equal(tips[1], [0.0, 0.0, 0.0])
