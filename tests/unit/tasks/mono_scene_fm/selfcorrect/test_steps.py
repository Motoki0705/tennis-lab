"""What the steps of a generation did: the measures of a view on errors that are put into
the teacher, and the tables on numbers that are known."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.evaluation.body import Motion
from src.tasks.mono_scene_fm.evaluation.metrics import score
from src.tasks.mono_scene_fm.events import scores
from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.selfcorrect import rise, steps, steps_summary
from src.tasks.mono_scene_fm.selfcorrect.steps import (
    COUNT,
    GEOMETRY,
    MAIN,
    MEASURES,
    ON_THE_WAY,
)
from src.tasks.mono_scene_fm.selfcorrect.tables import in_the_image
from src.tasks.mono_scene_fm.training.data import Example
from src.utils.io import load_json
from tests.support.tasks.mono_scene_fm.rally import DRAG, clip, rally
from tests.support.tasks.mono_scene_fm.selfcorrect import Sticks, statistics_of

NAMES = (MAIN, GEOMETRY, ON_THE_WAY)


class Bones:
    """In place of the body: the sticks, and no joints that need a skin."""

    def __init__(self) -> None:
        self.fk = Sticks()

    def skeleton(self, scene: Scene) -> Motion:
        frames, players = scene.players.shape[:2]
        return Motion(
            scene.ball.numpy(),
            scene.players[..., :3].numpy(),
            np.tile(np.eye(3), (frames, players, 1, 1)),
            self.fk.relative(scene).numpy(),
            np.zeros((frames, players, 0, 3)),
        )


BODY: Any = Bones()


@pytest.fixture(autouse=True)
def the_drag_of_the_rally(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scores, "DRAG", DRAG)


def view() -> Example:
    e = rally()
    frames = len(e.teacher["ball_3d"])
    seen: np.ndarray = np.ones((frames, 4), bool)
    seen[::7, 1] = False
    more = dict(
        player_smpl_valid=seen,
        player_kp_3d=np.zeros((frames, 4, 17, 3)),
        player_kp_3d_vis=np.zeros((frames, 4, 17), bool),
        body_camera_matches=np.ones(4, bool),
    )
    return replace(
        e, teacher=e.teacher | more, row=e.row | dict(match="match_001", frames=frames)
    )


E = view()
TARGET = E.target()
TRUTH = BODY.skeleton(TARGET)
LINE = steps.sight(E, TRUTH.ball.astype(np.float64))
BESIDE = np.cross(LINE, [0, 0, 1.0])
BESIDE /= np.linalg.norm(BESIDE, axis=-1, keepdims=True)


def ball(depth: float, across: float = 0) -> Motion:
    """Off by this many metres, seen from the camera."""
    return replace(TRUTH, ball=TRUTH.ball + depth * LINE + across * BESIDE)


def test_a_correction_has_a_size_a_gain_and_a_direction() -> None:
    found = steps.moves(E, TRUTH, ball(1.0), ball(0.4))
    for key in ("move_ball_m", "gain_ball_m", "move_ball_depth_m", "gain_ball_depth_m"):
        assert found[key] == pytest.approx(0.6, abs=1e-5)
    for key in ("closer_ball", "moved_ball", "cosine_ball", "cosine_ball_depth"):
        assert found[key] == pytest.approx(1)
    assert found["move_ball_across_m"] == pytest.approx(0, abs=1e-5)
    assert found["cosine_ball_across"] is None and found["moved_ball_across"] == 0

    away = steps.moves(E, TRUTH, ball(0.4), ball(1.0))
    assert away["cosine_ball"] == pytest.approx(-1) and away["closer_ball"] == 0
    assert away["gain_ball_m"] == pytest.approx(-0.6, abs=1e-5)
    # Right in the image, and not much better in depth.
    both = steps.moves(E, TRUTH, ball(1.0, 0.3), ball(0.99, 0))
    assert both["gain_ball_across_m"] == pytest.approx(0.3, abs=1e-5)
    assert both["gain_ball_depth_m"] == pytest.approx(0.01, abs=1e-5)
    assert 0.2 < both["cosine_ball"] < 0.35  # type: ignore[operator]


def test_a_small_move_counts_but_has_no_direction() -> None:
    found = steps.moves(E, TRUTH, ball(1.0), ball(0.995))
    assert found["gain_ball_m"] == pytest.approx(0.005, abs=1e-5)
    assert found["cosine_ball"] is None and found["moved_ball"] == 0
    assert found["move_pelvis_m"] == found["move_pose_mm"] == 0


def test_the_errors_are_those_of_the_tables() -> None:
    rng = np.random.default_rng(0)
    seen = replace(
        TRUTH,
        ball=TRUTH.ball + rng.normal(0, 0.3, TRUTH.ball.shape),
        pelvis=TRUTH.pelvis + rng.normal(0, 0.1, TRUTH.pelvis.shape),
        relative=TRUTH.relative + rng.normal(0, 0.03, TRUTH.relative.shape),
        coco=np.zeros((*TRUTH.pelvis.shape[:-1], 17, 3)),
    )
    found = steps.of_the_errors(E, TRUTH, seen)
    other = score(E, TRUTH, seen)["metrics"] | in_the_image(E, TRUTH, seen)[0]
    same = [key for key in (*steps.ERRORS, "smpl22_accel_mm", "shake_px") if other[key]]
    assert len(same) == 8
    assert [found[k] for k in same] == [other[k] for k in same]
    assert found["shake_teacher_px"] == other["shake_teacher_px"]


def test_an_error_has_a_depth_and_two_sides_of_the_net() -> None:
    line = steps.sight(E, TRUTH.pelvis.astype(np.float64))
    shift = np.array([0.2, 0.2, 0.5, 0.5])[:, None]
    seen = replace(ball(0.3, 0.4), pelvis=TRUTH.pelvis + shift * line)
    found = steps.of_the_errors(E, TRUTH, seen)
    expected = {
        "ball_m": 0.5,
        "ball_depth_m": 0.3,
        "ball_across_m": 0.4,
        "pelvis_m/near": 0.2,
        "pelvis_depth_m/near": 0.2,
        "pelvis_depth_m/far": 0.5,
        "pelvis_across_m/far": 0,
    }
    for key, value in expected.items():
        assert found[key] == pytest.approx(value, abs=1e-4)


def test_the_shape_is_a_part_of_the_error_of_the_pose() -> None:
    moments = statistics_of(E)
    static = TARGET.static + 2 * moments.std.static
    found = steps.of_the_shape(
        E, TRUTH, TARGET._replace(static=static), 30.0, BODY, moments
    )
    assert found["shape_error"] == pytest.approx(4, rel=1e-4)
    assert found["mpjpe_mm/teacher_shape"] == 0
    assert found["mpjpe_mm/of_the_shape"] == 30
    assert found["mpjpe_mm/mean_shape"] > 1  # type: ignore[operator]
    average = TARGET._replace(static=moments.mean.static)
    ours = steps.of_the_shape(E, TRUTH, average, 0.0, BODY, moments)
    theirs = 1000 * np.linalg.norm(
        BODY.skeleton(average).relative - TRUTH.relative, axis=-1
    ).mean(-1)
    assert ours["mpjpe_mm/mean_shape"] == pytest.approx(
        theirs[E.teacher["player_smpl_valid"]].mean(), rel=1e-5
    )


def generation() -> list[Scene]:
    """At first a ball that flies on as if there were no contact, and the truth at last.
    At the third step the two on the near side have changed their slots."""
    kernel: np.ndarray = np.ones(31) / 31
    smooth = np.stack(
        [
            np.convolve(np.pad(x, 15, mode="edge"), kernel, "valid")
            for x in TARGET.ball.numpy().T
        ],
        -1,
    )
    first = torch.from_numpy(smooth).float()
    scenes = []
    for i in range(COUNT):
        share = min(1.0, i / (COUNT - 2))
        scene = TARGET._replace(ball=first + share * (TARGET.ball - first))
        if i == 2:
            order = [1, 0, 2, 3]
            scene = Scene(scene.ball, scene.players[:, order], scene.static[order])
        scenes.append(scene)
    return scenes


def test_a_generation_from_its_first_step_to_the_scene() -> None:
    table = clip() | dict(disorder=[])
    found, teacher = steps.of_generation(
        E, table, TRUTH, generation(), BODY, statistics_of(E)
    )
    rows = found["steps"]
    assert rows.keys() == MEASURES.keys()
    assert {len(x) for x in rows.values()} == {COUNT}
    # The sudden change at a contact comes back, and the flights fall as they should.
    kept = rows["change_kept/bounce"]
    assert kept[0] < 0.7 and kept[-1] == pytest.approx(1)
    assert all(a < b for a, b in zip(kept[:-2], kept[1:-1], strict=True))
    near = rows["ball_m/bounce"]
    assert near[0] > 0.1 and near[-1] == pytest.approx(0, abs=1e-6)
    assert rows["motion_mps2"][-1] == pytest.approx(teacher["motion_mps2"], rel=1e-3)
    # A move is the way into a step. Nothing leads into the first one, or on from the last.
    for key in steps.MOVES:
        assert rows[key][0] is rows[key][-1] is None
    gains = rows["gain_ball_m"][1:-1]
    assert sum(gains) == pytest.approx(rows["ball_m"][0], rel=1e-4)
    assert found["whole"]["gain_ball_m"] == pytest.approx(rows["ball_m"][0], rel=1e-6)
    # Whoever is whose is found again at every step.
    assert found["reordered"] == [i in (2, 3) for i in range(COUNT)]
    assert max(rows["pelvis_m"]) == max(rows["shape_error"]) == 0


# The tables


def views(**changes: Any) -> list[dict[str, Any]]:
    """Two clips of each set. The main one gains 10 mm more at the steps with a drawing."""
    found = []
    for part in ("match_001", "match_006"):
        for n in range(2):
            generations = {}
            for name in NAMES:
                rows: dict[str, list[Any]] = {
                    key: [1.0 + 0.1 * n] * COUNT for key in MEASURES
                }
                for key in steps.MOVES:
                    rows[key][0] = rows[key][-1] = None
                rows["ball_m"] = [0.5 + 0.1 * n + 0.02 * (i == 0) for i in range(COUNT)]
                for gain in ("gain_ball_m", "gain_pelvis_m", "gain_pose_mm"):
                    for i in range(1, COUNT - 1):
                        more = i in (4, 8, 12) and name != GEOMETRY
                        rows[gain][i] = 0.001 * (n + 1) + 0.01 * more
                generations[name] = dict(
                    steps=rows,
                    whole=dict.fromkeys(steps.MOVES, 0.5),
                    reordered=[False] * COUNT,
                )
            same = dict(ball_m=0.0, pelvis_m=0.0, mpjpe_mm=0.0)
            found.append(
                dict(
                    file=f"{part}-{n}.npz",
                    set=part,
                    clip=f"{part}-{n}",
                    camera="cam0",
                    frames=9,
                    scores=generations,
                    teacher=dict(motion_mps2=1.0, shake_px=1.0) | steps.AS_THE_TEACHER,
                    apart=[same] * COUNT,
                    first=[same | dict(same_bits=True)],
                    last=[same] * 3,
                )
            )
    return found


def jobs_of(rows: list[dict[str, Any]]) -> Any:
    return {
        name: {
            part: {
                v["file"]: [
                    dict(
                        metrics={
                            k: v["scores"][name]["steps"][k][i] for k in steps.ERRORS
                        }
                    )
                    for i in range(COUNT - 1)
                ]
                for v in rows
                if v["set"] == part
            }
            for part in ("match_001", "match_006")
        }
        for name in NAMES
    }


def test_the_tables_have_the_first_step_beside_the_last_and_the_drawings() -> None:
    rows = views()
    result = steps_summary.summarize(rows, jobs_of(rows))
    assert result["checks"]["job"]["compared"] == 3 * 2 * 16 * 6
    assert result["checks"]["before_any_drawing"]["compared"] == 4 * 4
    found = result["sets"]["match_001"]
    whole = found["first_to_last"][MAIN]["ball_m"]
    assert whole["mean"] == pytest.approx(0.02) and whole["rallies"] == 2
    more = found["with_a_drawing"]
    assert [x["step"] for x in more] == [5] * 3 + [9] * 3 + [13] * 3
    ball_at_five = more[0]
    assert ball_at_five["more"]["mean"] == pytest.approx(0.01)
    assert ball_at_five["gain"][MAIN] - ball_at_five["gain"][GEOMETRY] == pytest.approx(
        0.01
    )
    assert ball_at_five["more_percent"] == pytest.approx(100 * 0.01 / 0.55)
    said = {x["what"]: x["right"] for x in found["expected"]}
    assert len(said) == 6 + 9
    assert said["球の誤差は、1 歩目が最後の ±5% 以内"] is True
    assert said["5 歩目の、主だけの球の改善は 2% 未満"] is True
    assert said["飛行中の運動方程式の残差は、最後の方が小さい"] is False

    labels = dict(zip(NAMES, ("主", "Geometry だけ", "途中"), strict=True))
    pages = steps_summary.document(rows, result["sets"], labels)
    assert len(pages["s"]) == len(pages["steps"]) == COUNT and pages["s"][-1] == 1
    reads = {k: v["reads_drawing"] for k, v in pages["generations"].items()}
    assert [i for i, x in enumerate(reads[MAIN]) if x] == [4, 8, 12]
    assert not any(reads[GEOMETRY])
    for own in (pages["sets"]["match_006"]["scores"][MAIN], pages["metrics"]):
        assert own.keys() == MEASURES.keys()
    cell = pages["sets"]["match_006"]["scores"][GEOMETRY]["gain_ball_m"]
    assert {len(x) for x in cell.values()} == {COUNT}
    assert cell["mean"][0] is cell["low"][0] is None and cell["clips"][:2] == [0, 2]
    assert pages["views"]["match_001-1.npz"]["scores"][MAIN]["ball_m"][0] == 0.62

    text = steps_summary.markdown(result, labels)
    assert "## match_001 の val" in text and "| **5** |" in text and "None" not in text
    assert "ビット単位で同じ" in text
    for line in text.splitlines():  # the one value that is no whole has no share
        if line.startswith("| MPJPE のうち体型の分"):
            assert line.split(" | ")[4] == "–"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda v: v["first"][0].update(ball_m=0.06), "Step 1 and steps-1-draw"),
        (
            lambda v: v["apart"].__setitem__(3, dict(ball_m=0, pelvis_m=1, mpjpe_mm=0)),
            "Steps 1 to 4",
        ),
        (lambda v: v["last"][1].update(mpjpe_mm=float("nan")), "The last step"),
        (
            lambda v: v["scores"][GEOMETRY]["steps"]["smpl22_px"].__setitem__(7, 9.0),
            "Other errors than those of the job",
        ),
    ],
)
def test_nothing_is_said_of_files_that_do_not_fit(change: Any, message: str) -> None:
    rows, jobs = views(), jobs_of(views())
    rows[2]["first"] = [dict(rows[2]["first"][0])]
    rows[2]["apart"] = list(rows[2]["apart"])
    rows[2]["last"] = [dict(x) for x in rows[2]["last"]]
    change(rows[2])
    with pytest.raises(ValueError, match=message):
        steps_summary.summarize(rows, jobs)


def test_the_same_step_of_two_jobs_may_be_rounded_otherwise() -> None:
    rows = views()
    rows[2]["first"] = [dict(rows[2]["first"][0], ball_m=0.02, same_bits=False)]
    result = steps_summary.summarize(rows, jobs_of(rows))
    found = result["checks"]["one_step"]
    assert not found["same_bits"] and found["largest"]["ball_m"] == 0.02
    assert found["largest_in"]["ball_m"] == "match_006-0.npz"
    text = steps_summary.markdown(result, dict.fromkeys(NAMES, "名"))
    assert "同じでない" in text and "球 0.02 m（match_006-0、上限 0.05）" in text


def test_the_steps_after_a_drawing_may_differ() -> None:
    rows = views()
    rows[0]["apart"] = [*rows[0]["apart"][:4], dict(ball_m=1, pelvis_m=1, mpjpe_mm=9)]
    rows[0]["apart"] += rows[1]["apart"][5:]
    assert steps_summary.summarize(rows, jobs_of(rows))["checks"]


# The last weights beside those on the way


def with_changes(changes: dict[str, dict[str, tuple[float, ...]]]) -> Any:
    """Views of five clips, where the last weights are worse by these numbers."""
    found = []
    for part in ("match_001", "match_006"):
        for n in range(5):
            before = {key: [1.0] * COUNT for key in (*steps.ERRORS, *steps.SPLIT)}
            before["mpjpe_mm"] = [100.0] * COUNT
            after = {key: list(x) for key, x in before.items()}
            for key, more in changes.get(part, {}).items():
                after[key][-1] += more[n]
            scores = {MAIN: dict(steps=after), ON_THE_WAY: dict(steps=before)}
            found.append(dict(set=part, clip=f"{part}-{n}", scores=scores))
    return found


def right(changes: dict[str, dict[str, tuple[float, ...]]], tmp_path: Path) -> Any:
    rise.write(tmp_path, with_changes(changes))
    return load_json(tmp_path / "rise.json")


DEEPER: dict[str, tuple[float, ...]] = dict(
    ball_depth_m=(0.1, 0.2, 0.3, 0.4, 0.5),
    pelvis_depth_m=(0.1, 0.1, 0.1, 0.1, 0.2),
    pelvis_m=(0.1, 0.1, 0.1, 0.1, 0.2),
)


def test_where_the_last_weights_are_worse(tmp_path: Path) -> None:
    found = right(
        dict(match_001=DEEPER, match_006=dict(pelvis_m=(0.05,) * 5)), tmp_path
    )
    cell = found["sets"]["match_001"]["last"]["ball_depth_m"]
    assert cell["mean"] == pytest.approx(0.3) and cell["worse"] == 5
    assert (cell["before"], cell["after"]) == (1, pytest.approx(1.3))
    # Without the three clips that got worse the most.
    assert cell["without_the_worst"] == pytest.approx(0.15)
    assert not found["sets"]["match_001"]["first"]["ball_depth_m"]["mean"]
    assert [x["right"] for x in found["judged"]] == [True] * 4
    text = (tmp_path / "rise.md").read_text()
    assert "001 の値。体型の分" in text and "視線方向 +0.300 [" in text
    assert "+0.300 [" in text and "| match_001-4 | +0.000 | +0.200 | +0.0 |" in text


@pytest.mark.parametrize(
    ("part", "changes", "wrong"),
    [
        # 2% of the error of the pose is not less than 2%.
        ("match_001", {"mpjpe_mm/of_the_shape": (2.0,) * 5}, 0),
        ("match_001", dict(ball_across_m=(0.4,) * 5), 1),
        ("match_001", dict(ball_depth_m=(-0.5, 0.1, 0.1, 0.1, 0.5)), 1),
        ("match_006", dict(pelvis_m=(0.12,) * 5), 2),
        ("match_006", dict(pelvis_m=(-0.05,) * 5), 2),
    ],
)
def test_a_guess_is_wrong(
    part: str, changes: dict[str, tuple[float, ...]], wrong: int, tmp_path: Path
) -> None:
    both: dict[str, dict[str, tuple[float, ...]]] = dict(
        match_001=dict(DEEPER), match_006=dict(pelvis_m=(0.05,) * 5)
    )
    both[part] |= changes
    found = right(both, tmp_path)["judged"]
    assert [x["right"] for x in found] == [i != wrong for i in range(4)]


def test_the_first_estimate_did_not_stay_as_good(tmp_path: Path) -> None:
    views = with_changes(dict(match_001=DEEPER, match_006=dict(pelvis_m=(0.05,) * 5)))
    for view in views:
        view["scores"][MAIN]["steps"]["mpjpe_mm"][0] += 1
    rise.write(tmp_path, views)
    found = load_json(tmp_path / "rise.json")["judged"][3]
    assert not found["right"] and "MPJPE" in found["found"]
