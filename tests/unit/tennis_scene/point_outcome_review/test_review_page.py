"""The point review page payload: pair words, video tiles and the clip window."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene import point_outcome_review as review
from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    ClipTimeline,
    annotated_clip_timeline,
)
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.point_outcome_review.labels import explain_rationale
from src.tennis_scene.point_outcomes import (
    outcome_annotation_sha256,
    read_match_point_outcomes,
    review_input_sha256,
)
from tests.support.tennis_scene.analytics_identity import make_reviewable_match


def test_tiles_place_each_camera_in_reading_order() -> None:
    size, tiles = review.review_tiles(("cam0", "cam1", "cam2", "cam3"))
    assert size == (2560, 1440)
    assert tiles == {
        "cam0": (0, 0, 1280, 720), "cam1": (1280, 0, 1280, 720),
        "cam2": (0, 720, 1280, 720), "cam3": (1280, 720, 1280, 720),
    }
    size, tiles = review.review_tiles(("cam2", "cam0", "cam4", "cam1", "cam3"))
    assert size == (3840, 1440)
    assert tiles["cam4"] == (2560, 0, 1280, 720)
    assert tiles["cam1"] == (0, 720, 1280, 720)
    assert review.review_tiles(("cam1",)) == ((1280, 720), {"cam1": (0, 0, 1280, 720)})
    for cameras in ((), ("cam0", "cam0")):
        with pytest.raises(ValueError, match="distinct cameras"):
            review.review_tiles(cameras)


def test_review_video_stacks_the_tiles_it_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    layout = MatchLayout(tmp_path / "match_001")
    cameras = ("cam0", "cam1", "cam2")
    clip = ClipManifest(
        layout.clip_dir("clip_004"), layout.clip_id("clip_004"), layout.match_id, "clip_004",
        59.94, 400, 1920, 1080, cameras, tuple(f"{camera}.mp4" for camera in cameras), (),
    )
    calls: list[list[str]] = []
    monkeypatch.setattr(
        subprocess, "run", lambda args, check: calls.append(args)
    )
    review._review_video(clip, layout, 40, 160, tmp_path / "clip_004.mp4")
    (args,) = calls
    graph = args[args.index("-filter_complex") + 1]
    assert graph.count("trim=start_frame=40:end_frame=160") == 3
    assert graph.count("scale=1280:720") == 3
    assert "xstack=inputs=3:fill=black:layout=0_0|1280_0|0_720[review]" in graph
    assert args[args.index("-g") + 1] == "30"
    assert args.count("-threads") == 4
    inputs = [args[index + 1] for index, value in enumerate(args) if value == "-i"]
    assert [Path(path).name for path in inputs] == ["cam0.mp4", "cam1.mp4", "cam2.mp4"]


@pytest.mark.parametrize(
    ("side", "team", "expected"),
    [(1, "A", {"A": 1, "B": -1}), (-1, "A", {"A": -1, "B": 1}), (1, "B", {"B": 1, "A": -1})],
)
def test_pairs_follow_the_winner_side(side: int, team: str, expected: dict[str, int]) -> None:
    assert review.side_by_team({"winner_side": side, "winner_team": team}) == expected


def test_pairs_are_unknown_without_a_winner_and_reject_bad_values() -> None:
    assert review.side_by_team({"winner_side": None, "winner_team": "A"}) is None
    assert review.side_by_team({"winner_side": 1, "winner_team": None}) is None
    for side, team in ((2, "A"), (True, "A"), (1, "C")):
        with pytest.raises(ValueError, match="Invalid winner side or team"):
            review.side_by_team({"winner_side": side, "winner_team": team})


def _point(**values: Any) -> dict[str, Any]:
    return {"deciding_contact_event_id": None, "terminal_frame": None, **values}


def test_focus_loops_from_before_the_deciding_shot_to_after_the_end() -> None:
    frames = {"e5": 300, "e6": 326}
    fps = 59.94005994005994
    point = _point(deciding_contact_event_id="e5", terminal_frame=326)
    assert review.focus_range(point, frames, fps, 179, 356) == {
        "start": 300 - 30, "stop": 356, "basis": "decision_to_end",
    }
    assert review.focus_range(point, frames, fps, 100, 600) == {
        "start": 270, "stop": 326 + 1 + 60, "basis": "decision_to_end",
    }
    # The terminal frame alone, a contact outside the annotation, and no anchor.
    for contact in (None, "excluded"):
        assert review.focus_range(
            _point(deciding_contact_event_id=contact, terminal_frame=326), frames, fps, 100, 600,
        ) == {"start": 296, "stop": 387, "basis": "end"}
    assert review.focus_range(_point(deciding_contact_event_id="e5"), frames, fps, 100, 600) == {
        "start": 270, "stop": 361, "basis": "decision",
    }
    assert review.focus_range(_point(), frames, fps, 100, 600) == {"start": 100, "stop": 600, "basis": "clip"}


def test_main_camera_names_the_cited_camera_or_why_not() -> None:
    cameras = ("cam0", "cam1", "cam2")
    cited = {"evidence": {"cameras": ["cam2", "cam1"], "frames": []}}
    assert review.main_camera(cited, cameras) == {"camera": "cam2", "cited": "cam2", "issue": None}
    missing = {"evidence": {"cameras": ["cam7"], "frames": []}}
    assert review.main_camera(missing, cameras) == {
        "camera": "cam0", "cited": "cam7", "issue": "evidence_camera_missing",
    }
    silent: dict[str, Any] = {"evidence": {"cameras": [], "frames": []}}
    assert review.main_camera(silent, cameras) == {
        "camera": "cam0", "cited": None, "issue": "no_evidence_camera",
    }


def test_rationale_separates_the_appended_score_check() -> None:
    fps = 59.94005994005994
    text = (
        "cam0でレシーブの球がベースライン後方で反発する。f833の動作は着地後。"
        " 手動得点は A (-1Y)。 映像判定の得点側は +1Y。"
    )
    assert explain_rationale(text, fps) == {
        "observation": "cam0でレシーブの球がベースライン後方で反発する。13.90秒の動作は着地後。",
        "score": {"manual_team": "A", "manual_side": -1, "visual_side": 1},
    }
    assert explain_rationale("網が揺れる。 手動得点は B (+1Y)。", fps)["score"] == {
        "manual_team": "B", "manual_side": 1, "visual_side": None,
    }
    # Text in another shape is kept whole. Words containing f-digits are not frames.
    other = "手動得点は A。ref12 と cam1f3 を見る。"
    assert explain_rationale(other, fps) == {"observation": other, "score": None}


def _payload(page: str) -> dict[str, Any]:
    found = re.search(r'<script id="review-data" type="application/json">(.*?)</script>', page)
    assert found is not None
    data: dict[str, Any] = json.loads(found[1])
    return data


@pytest.fixture
def match(tmp_path: Path) -> MatchLayout:
    return make_reviewable_match(tmp_path)


def _timelines(layout: MatchLayout) -> dict[str, ClipTimeline]:
    release = read_annotated_match(layout.root)
    return {clip.clip_id: annotated_clip_timeline(clip) for clip in release.clips}


def test_page_carries_pairs_sides_and_windows_for_each_clip(
    match: MatchLayout, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded: list[tuple[str, int, int]] = []
    monkeypatch.setattr(
        review, "_review_video",
        lambda clip, _layout, start, stop, dst: encoded.append((clip.clip_name, start, stop)),
    )
    outcome = read_match_point_outcomes(match)
    names = ("clip_030", "clip_009")
    page = review.prepare_review(match, outcome, tmp_path, names, _timelines(match))
    data = _payload(page)
    assert [row["name"] for row in data["rows"]] == list(names)
    assert data["causes"][0] == "net_error" and data["unreturned_details"] == ["serve_ace", "rally_untouched"]
    assert data["labels"]["causes"]["unreturned"] == "返球なし"
    assert data["labels"]["subtypes"]["groundstroke_forehand"] == ["フォアハンド", "フォア"]
    row = data["rows"][1]
    clip_id = match.clip_id("clip_009")
    point = outcome.points[clip_id]
    assert row["input_sha256"] == review_input_sha256(
        point, outcome_annotation_sha256(outcome.annotations[clip_id])
    )
    # The fixture's cam0 hints put the near server on -1 and the far hitter on +1.
    contacts = {contact["id"]: contact for contact in row["contacts"]}
    assert {key: (value["side"], value["in_point"]) for key, value in contacts.items()} == {
        "e001": (-1, True), "e002": (None, True), "e003": (None, False), "e004": (-1, True),
        "e005": (None, True), "e006": (1, True), "e007": (None, True),
    }
    assert row["side_by_team"] is None
    assert row["main_camera"] == {"camera": "cam0", "cited": "cam0", "issue": None}
    assert row["video"] == {"width": 1280, "height": 720, "tiles": {"cam0": [0, 0, 1280, 720]}}
    assert (row["start"], row["stop"]) == (0, 36)
    assert row["focus"] == {"start": 0, "stop": 36, "basis": "clip"}
    assert row["rationale"] == {"observation": "Fixture", "score": None}
    assert encoded == [("clip_030", 0, 36), ("clip_009", 0, 36)]


def test_page_refuses_contacts_that_differ_from_the_ingested_timeline(
    match: MatchLayout, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(review, "_review_video", lambda *_args: None)
    outcome = read_match_point_outcomes(match)
    timelines = _timelines(match)
    clip_id = match.clip_id("clip_009")
    timeline = timelines[clip_id]
    timelines[clip_id] = replace(timeline, adopted_events=timeline.adopted_events[:-1])
    with pytest.raises(ValueError, match="Point estimates and ingested contacts differ: match_001/clip_009"):
        review.prepare_review(match, outcome, tmp_path, ("clip_009",), timelines)
