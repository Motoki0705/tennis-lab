"""採点の数え方を、手で数えられる小さな例で確かめる。

実行: PYTHONPATH=$PWD .venv/bin/python -m pytest knowledge/runs/run-i5086-2d-limits/test_scores.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))

from labels import BallVideo, PlayerBox, reconstructed_players  # noqa: E402
from pseudo_boxes import bridged, refit  # noqa: E402
from score_ball import (  # noqa: E402
    downscale_shift,
    resting,
    run_summary,
    runs,
    summary,
    tally,
)
from score_people import matched, miss_runs  # noqa: E402

NAN = float("nan")


def ball(states: list[str], xy: list[tuple[float, float]]) -> BallVideo:
    count = len(states)
    return BallVideo(np.array(states, object), np.array(xy, float), np.full(count, "near"), np.full(count, 3.0), np.ones(count, bool))


def test_ball_counts_separate_silent_wrong_place_and_out_of_frame() -> None:
    truth = ball(["visible"] * 4 + ["out_of_frame"] * 2 + ["excluded"], [(100, 100)] * 4 + [(NAN, NAN)] * 3)
    prediction = np.array([
        [106, 100, 1],  # ちょうど 6 px: 検出
        [106.1, 100, 1],  # わずかに外: 違う場所
        [NAN, NAN, NAN],  # 出力なし
        [100, 100, 1],  # 検出
        [5, 5, 1],  # 画面外なのに出力: 誤検出
        [NAN, NAN, NAN],  # 画面外で出力なし: 数えない
        [100, 100, 1],  # 採点しないコマ
    ])  # fmt: skip
    result = summary([tally(prediction, truth, np.ones(7, bool), 6.0)])
    assert (result["hit"], result["wrong_place"], result["silent"], result["false_out"]) == (2, 1, 1, 1)
    assert result["recall"] == pytest.approx(2 / 4)
    assert result["precision"] == pytest.approx(2 / 4)
    assert result["f1"] == pytest.approx(0.5)


def test_unused_frames_do_not_enter_any_count() -> None:
    truth = ball(["visible", "out_of_frame"], [(0, 0), (NAN, NAN)])
    result = summary([tally(np.array([[0, 0, 1], [9, 9, 1.0]]), truth, np.zeros(2, bool), 6.0)])
    assert result["visible"] == result["predictions"] == 0


def test_miss_runs_stop_where_the_ball_is_not_scored() -> None:
    missed = np.array([1, 1, 0, 1, 1, 1], bool)
    visible = np.array([1, 1, 1, 1, 0, 1], bool)
    assert runs(missed & visible, visible) == [2, 1, 1]
    assert run_summary([2, 1, 1])["max_frames"] == 2


def test_only_a_ball_that_stays_put_counts_as_resting() -> None:
    time = np.arange(-30, 31)
    toss = np.stack([np.zeros(61), 0.05 * time**2], 1)  # 頂点では遅いが、前後 0.25 秒では動いている
    assert not resting(toss).any()
    assert resting(np.full((61, 2), 5.0)).all()
    gone = np.full((61, 2), NAN)
    assert not resting(gone).any()


@pytest.mark.parametrize("height", [144, 216, 360, 720, 1080])
def test_downscaled_input_gets_the_same_offset_as_the_main_condition(height: int) -> None:
    position = 700.0  # 1080p の画素
    small = (position + 0.5) * height / 1080 - 0.5  # 縮小は画素の中心をそろえる
    restored = small * 1080 / height + downscale_shift("wasb", height)  # 前処理と戻しは角をそろえる
    main = ((position + 0.5) * 720 / 1080 - 0.5) * 1080 / 720
    assert restored == pytest.approx(main)
    assert downscale_shift("totnet", height) == 0


def test_one_prediction_is_not_shared_by_two_people() -> None:
    truth = np.array([[0, 0, 10, 10], [2, 0, 12, 10.0]])
    quality = matched(truth, np.array([[0, 0, 10, 10.0]]))
    assert quality.tolist() == [1.0, 0.0]
    assert matched(truth, np.zeros((0, 4))).tolist() == [0.0, 0.0]


def test_matching_maximises_the_total_and_needs_half_overlap() -> None:
    truth = np.array([[0, 0, 10, 10], [50, 0, 60, 10.0]])
    found = np.array([[50, 0, 60, 10], [0, 0, 10, 5], [0, 0, 10, 4.9]])
    quality = matched(truth, found)
    assert quality[0] == pytest.approx(0.5) and quality[1] == pytest.approx(1.0)
    assert matched(truth[:1], found[2:])[0] == 0


def test_player_miss_runs_split_at_unlabelled_frames() -> None:
    frames = [0, 1, 2, 4, 5]
    players = [PlayerBox("k", frame, "A", np.array([0, 0, 1, 1.0]), "far", 0.0, True, False) for frame in frames]
    result = miss_runs(players, np.array([True, False, False, False, True]), np.ones(5, bool))
    assert (result["runs"], result["max_frames"]) == (2, 2)
    assert result["longest"][0] == (2, "k", "A", 1)


def test_the_overlap_limit_can_be_changed() -> None:
    truth, found = np.array([[0, 0, 10, 10.0]]), np.array([[0, 0, 10, 4.0]])
    assert matched(truth, found).tolist() == [0]
    assert matched(truth, found, 0.3) == pytest.approx([0.4])


def test_refit_recovers_a_known_pose_and_ignores_missing_joints() -> None:
    rng = np.random.default_rng(0)
    source = rng.normal(size=(5, 17, 3))
    turns = Rotation.from_euler("zyx", rng.uniform(-2, 2, (5, 3))).as_matrix()
    shift = rng.normal(size=(5, 1, 3)) * 10
    target = 1.1 * np.einsum("tij,tvj->tvi", turns, source) + shift
    valid = np.ones((5, 17), bool)
    valid[1, :9], target[1, :9] = False, 99.0  # 残り 8 関節: 合わせられる
    valid[2, :10] = False  # 残り 7 関節: 合わせない
    source[3] = 0.0  # 身体が復元されていないコマ
    scale, rotation, centers, usable = refit(source, target, valid)
    assert usable.tolist() == [True, True, False, False, True]
    assert scale == pytest.approx(1.1)
    placed = scale * np.einsum("tij,tvj->tvi", rotation, source - centers[:, :1]) + centers[:, 1:]
    for frame in (0, 1, 4):
        assert placed[frame][valid[frame]] == pytest.approx(target[frame][valid[frame]])


def test_boxes_without_a_body_come_from_the_neighbours() -> None:
    boxes = np.array([[[0, 0, 10, 10], [500, 500, 500, 500], [4, 0, 14, 10]]], float)
    result = bridged(boxes, np.array([True, False, True]))
    assert result[0].tolist() == [[0, 0, 10, 10], [2, 0, 12, 10], [4, 0, 14, 10]]


def test_reconstructed_boxes_keep_names_and_skip_mostly_hidden_players(tmp_path: Path) -> None:
    key = "video_000+clip_000+cam0"
    near, far = np.array([100, 100, 200, 300.0]), np.array([500, 50, 520, 100.0])
    boxes = np.stack([np.stack([far, far, far]), np.stack([near, near, [100, 100, 140, 300]])])[:, None].repeat(3, 1)
    full = np.stack([np.stack([far, far, far]), np.stack([near, near, near])])[:, None].repeat(3, 1)
    measured = np.ones((2, 3, 3), bool)
    measured[1, 0, 1] = False
    np.savez(tmp_path / "video_000+clip_000.npz", boxes=boxes, full=full, measured=measured)
    players = [PlayerBox(key, frame, person, box + 3, side, 0.0, True, False)
               for frame in range(2) for person, box, side in (("A", near, "near"), ("B", far, "far"))]  # fmt: skip
    result = {(p.person, p.frame): p for p in reconstructed_players(tmp_path, players, {(key, 0): np.array([[150, 100, 250, 300.0]])})}
    assert len(result) == 6 and result["A", 0].side == "near" and result["B", 2].side == "far"
    assert result["A", 0].box == pytest.approx(near) and result["A", 0].overlap == pytest.approx(0.5)
    assert [result["A", frame].original for frame in range(3)] == [True, False, True]
    assert [result["A", frame].limbs_only for frame in range(3)] == [False, False, True]
