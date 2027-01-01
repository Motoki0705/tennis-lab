"""採点の数え方を、手で数えられる小さな例で確かめる。

実行: PYTHONPATH=$PWD .venv/bin/python -m pytest knowledge/runs/run-i5086-validation-set/test_validation_set.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from ball_review import candidate, numbers  # noqa: E402
from ball_truth import nearest_filled  # noqa: E402
from failures import changes, origin, padded, shares  # noqa: E402
from player_truth import EDGE, View, gaps  # noqa: E402
from score_detection import filled  # noqa: E402
from score_tracking import grouped, identity_counts, match  # noqa: E402
from selection_losses import jumps  # noqa: E402
from summaries import draws, f1, ratio, report  # noqa: E402
from track_players import without_lens  # noqa: E402

from src.utils.geometry.lens import LensCamera  # noqa: E402
from src.utils.geometry.triangulation import PinholeCamera  # noqa: E402


def test_pose_gaps_have_the_length_of_their_run_and_open_ends_are_marked() -> None:
    valid = np.array([0, 1, 0, 0, 1, 1, 0], bool)
    assert gaps(valid).tolist() == [EDGE, 0, 2, 2, 0, 0, EDGE]


def test_identity_counts_switch_fragment_and_unscored_gap() -> None:
    # 選手 0: 軌跡 0,0,なし,0,1 → 分断 1、切替 1。選手 1: 正解のない区間の途切れは数えない
    partner = np.array([[0, 0, -1, 0, 1], [2, -1, -1, 2, 2]])
    scored = np.array([[1, 1, 1, 1, 1], [1, 0, 0, 1, 1]], bool)
    assert identity_counts(partner, scored, 3) == {"idtp": 3 + 3, "switches": 1, "fragments": 1}


def test_match_separates_players_others_and_unclear_boxes() -> None:
    truth = np.array([[[0, 0, 10, 20]], [[100, 0, 110, 20]]], float)
    boxes = np.array([[[0, 0, 10, 20]], [[8, 0, 18, 20]], [[50, 0, 60, 20]], [[100, 15, 110, 35]]], float)
    known = np.ones((2, 1), bool)
    partner, others, unclear = match(truth, known, boxes, np.ones((4, 1), bool))
    assert partner.tolist() == [[0], [-1]]
    assert (others.tolist(), unclear.tolist()) == ([1], [2])
    # 位置の分からない選手には対応させないが、その枠に触れる検出は非選手と数えない
    partner, others, unclear = match(truth, np.array([[True], [False]]), boxes, np.ones((4, 1), bool))
    assert (partner.tolist(), others.tolist(), unclear.tolist()) == ([[0], [-1]], [1], [2])


def test_grouped_takes_the_box_of_the_source_row() -> None:
    boxes = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)
    result = grouped(boxes, np.array([[1, -1, 0]]))
    assert result[0, 0].tolist() == boxes[1, 0].tolist()
    assert np.isnan(result[0, 1]).all()
    assert result[0, 2].tolist() == boxes[0, 2].tolist()


def test_bootstrap_keeps_the_number_of_clips_of_every_setup() -> None:
    setups = ["S1", "S1", "S2", "S2", "S2"]
    weights = draws(setups)
    assert (weights[:, :2].sum(1) == 2).all()
    assert (weights[:, 2:].sum(1) == 3).all()
    same = report([{"hit": 1, "all": 2, "given": 2}] * 5, setups, {"recall": ratio("hit", "all"), "f1": f1("hit", "all", "given")})
    assert same["recall"]["value"] == same["recall"]["low"] == same["recall"]["high"] == 0.5
    assert same["f1"]["by_setup"] == {"S1": 0.5, "S2": 0.5}
    pooled = report([{"hit": 9, "all": 10, "given": 1}, {"hit": 0, "all": 90, "given": 1}], ["S1", "S1"], {"recall": ratio("hit", "all")})
    assert pooled["recall"]["value"] == pytest.approx(0.09)  # クリップの平均ではなく、件数の合計


def test_review_numbers_and_flat_tiles() -> None:
    assert numbers("3 5-7  10") == [3, 5, 6, 7, 10]
    image = np.zeros((48, 48, 3), np.uint8)
    assert candidate(image, image)[1] == (24.0, 24.0)
    spot = image.copy()
    spot[30:33, 20:23] = 200
    assert candidate(spot, image)[1] == pytest.approx((21.0, 31.0), abs=0.05)


def test_filling_stops_beyond_the_limit() -> None:
    values = np.full((7, 1), np.nan)
    values[0], values[2] = 0.0, 4.0
    assert nearest_filled(values, 2)[:, 0].tolist()[:5] == [0.0, 2.0, 4.0, 4.0, 4.0]
    assert np.isnan(nearest_filled(values, 2)[5:]).all()


def test_projection_through_the_lens_is_undone_for_the_feet() -> None:
    rotation = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    still = np.zeros((1, 3))
    camera = PinholeCamera("cam1", np.array([[954.0, 0, 960], [0, 954, 540], [0, 0, 1]]), rotation, np.array([0.0, 2.5, 19.0]))
    bent = PinholeCamera("cam1", np.array([[1029.6, 0, 960], [0, 1029.6, 540], [0, 0, 1]]), rotation, np.array([0.0, 2.5, 19.0]))
    picture = np.array([[950.0, 0, 960], [0, 950, 540], [0, 0, 1]])
    view = View(camera, picture, LensCamera(bent, "fisheye", (0.0573, -0.0071)), still[:, :2], still)
    straight = View(camera, picture, None, still[:, :2], still)
    foot = np.array([[[5.0, -8.0, 0.0]]])
    filmed, flat = (item.filmed(foot, np.array([0]))[0, 0] for item in (view, straight))
    assert np.hypot(*(filmed - flat)) > 5  # 歪みを無視すると、ずれが見える大きさ
    box = np.array([filmed[0] - 20, filmed[1] - 90, filmed[0] + 20, filmed[1]], np.float32)[None, None]
    moved = without_lens(box, np.ones((1, 1), bool), view)[0, 0]
    assert ((moved[0] + moved[2]) / 2, moved[3]) == pytest.approx(tuple(flat), abs=0.01)
    assert camera.backproject_to_plane(np.array([[(moved[0] + moved[2]) / 2, moved[3]]], float))[0][0, :2] == pytest.approx((5.0, -8.0), abs=0.01)


def test_changes_separate_lost_frames_from_frames_without_truth() -> None:
    partner = np.array([4, 4, -1, -1, 5, 5, -1, 5])
    scored = np.array([1, 1, 1, 1, 1, 1, 0, 1], bool)  # 6 は正解がないコマ
    seen = np.array([1, 1, 0, 1, 1, 1, 0, 1], bool)
    found = changes(partner, scored, seen, np.zeros(8))
    assert len(found) == 1
    assert (found[0]["last_frame"], found[0]["next_frame"], found[0]["id_changed"], found[0]["scored_between"], found[0]["detector_missed"]) == (1, 4, True, 2, 1)


def test_padded_detections_and_overlap_share() -> None:
    boxes, strong = padded(np.array([0, 2, 2, 3]), np.arange(12.0).reshape(3, 4), np.array([0.9, 0.2, 0.3]))
    assert strong.tolist() == [[True, False, True], [False, False, False]]
    assert boxes[0, 2].tolist() == [8, 9, 10, 11]
    pair = np.array([[[0, 0, 10, 10]], [[5, 0, 25, 10]]], float)
    assert shares(pair, np.ones((2, 1), bool))[:, 0].tolist() == [0.5, 0.25]


def test_groups_without_truth_are_left_out() -> None:
    counts = [{"all_hit": 1, "all_total": 2, "far_200_hit": 0, "far_200_total": 0}, {"all_hit": 0, "all_total": 3, "far_200_hit": 0, "far_200_total": 0}]
    assert filled(counts, "_total") == ["all"]


def test_the_origin_of_a_changed_identity() -> None:
    partner = np.array([[1, 1, 2, 2, 1, 3], [2, 2, 1, -1, -1, -1]])
    assert origin(partner, 0, 1, 2) == "other"
    assert origin(partner[:1], 0, 3, 4) == "own"
    assert origin(partner, 0, 4, 5) == "fresh"


def test_cuts_are_split_by_the_player_on_both_sides() -> None:
    partner = np.array([[0] * 20 + [0] * 20 + [-1] * 20, [-1] * 40 + [0] * 20])
    fragments = [{"row": 0, "start": 0, "end": 20}, {"row": 0, "start": 20, "end": 40}, {"row": 0, "start": 40, "end": 60}, {"row": 1, "start": 0, "end": 9}, {"row": 1, "start": 9, "end": 60}]
    counts, same = jumps(fragments, partner, 59.94)
    assert counts == {"cut_same_player": 1, "cut_other_player": 1, "cut_unknown": 0}
    assert same == [(0, 0, 20)]
