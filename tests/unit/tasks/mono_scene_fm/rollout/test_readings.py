"""The measures of saved generations, on errors that were put into the truth."""

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.events import detections
from src.tasks.mono_scene_fm.events.from_scene import read_scene
from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.rollout.calibration import errors_of, likelihood
from src.tasks.mono_scene_fm.rollout.conditions import to_report
from src.tasks.mono_scene_fm.rollout.foot_teacher import STATES
from src.tasks.mono_scene_fm.rollout.objective import Scored
from src.tasks.mono_scene_fm.rollout.readings import BINS
from src.tasks.mono_scene_fm.rollout.schedule import Draw
from src.tasks.mono_scene_fm.rollout.terms import View
from src.tasks.mono_scene_fm.selfcorrect.contacts import RATE
from src.tasks.mono_scene_fm.selfcorrect.score import scene_of
from tests.support.tasks.mono_scene_fm.generations import (
    perfect,
    scorer,
    swapped,
    view,
)
from tests.support.tasks.mono_scene_fm.rally import (
    FIRST,
    KNOWN,
    RETURN,
    SECOND,
    SERVE,
    clock,
    known,
    path,
)
from tests.support.tasks.mono_scene_fm.rollout import EveryFoot
from tests.support.tasks.mono_scene_fm.selfcorrect import CPU, DOUBLES

CONDITIONS = to_report("step-before", (4,))
MAIN, NONE, UNDRAWN = (c.name for c in CONDITIONS)
TIME = clock()


def measured(change=None, after=None, reported=(MAIN,)):
    e = view()
    record, kept = perfect(e, CONDITIONS, change)
    kept = after(kept) if after else kept
    return scorer().score("match_001", e, record, kept, reported)


def test_the_teacher_has_no_error():
    found = measured()
    assert all(
        v == pytest.approx(0, abs=1e-4)
        for node in found["nodes"]
        for k, v in node["errors"].items()
        if k != "mpjpe_mean_shape_mm"
    )
    end, said = found["ends"][MAIN], found["said"][MAIN]
    assert found["ends"].keys() == {MAIN, NONE, UNDRAWN}
    assert found["said"].keys() == {MAIN}
    for name in ("ball_m", "pelvis_m", "mpjpe_mm", "smpl22_accel_mm"):
        assert end["metrics"][name] == pytest.approx(0, abs=1e-4)
    assert end["contact"]["velocity_mps/shot"] == pytest.approx(0, abs=1e-4)
    players = said["players"]
    for name in players:
        if f"{name}_teacher" in players and players[name] is not None:
            assert players[name] == pytest.approx(players[f"{name}_teacher"])
    shots = [said["counts"][f"reach_m/{k}"] for k in ("by_distance", "by_band")]
    assert sum(shots) + said["counts"]["reach_left_out"] == 2


def test_only_the_steps_of_a_condition_count_for_it():
    """What reads the drawing is wrong, and nobody else's step."""

    def change(i, node, kept):
        if node.number == 5 and node.read.redrawn:
            kept.ball[i, :, 1] += 0.5

    found = measured(change)
    errors = [found["nodes"][i]["errors"]["ball_m"] for i in found["conditions"][MAIN]]
    assert errors[4] == pytest.approx(0.5, abs=1e-5)
    assert sum(errors) == pytest.approx(0.5, abs=1e-3)
    for name in (NONE, UNDRAWN):
        nodes = [
            found["nodes"][i]["errors"]["ball_m"] for i in found["conditions"][name]
        ]
        assert max(nodes) < 1e-4


def noisy(i, node, kept):
    rng = np.random.default_rng(node.number)
    kept.ball[i] += rng.normal(0, 0.2, kept.ball[i].shape)
    kept.players[i, ..., :3] += rng.normal(0, 0.1, kept.players[i, ..., :3].shape)
    kept.log_variance[i] = rng.uniform(-3, 3, kept.log_variance[i].shape)
    kept.logits[i] = rng.normal(0, 2, kept.logits[i].shape)
    kept.hitter[i] = rng.normal(0, 2, kept.hitter[i].shape)
    kept.feet[i] = rng.normal(0, 2, kept.feet[i].shape)


def same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            same(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            same(x, y)
    else:
        assert a == (b if a is None else pytest.approx(b, rel=1e-4, abs=1e-5))


def test_players_that_have_changed_places_are_put_back():
    """And with them all that the heads say of them."""
    a, b = measured(noisy), measured(noisy, swapped)
    assert a["nodes"][-1]["order"] == [0, 1, 2, 3]
    assert b["nodes"][-1]["order"] == [1, 0, 2, 3]
    same(a["said"], b["said"])
    same(a["ends"], b["ends"])


def test_how_sure_a_step_is_stands_beside_its_error():
    """The camera looks along +Y, so this is a depth."""

    def change(i, node, kept):
        kept.ball[i, :, 1] += 0.5
        kept.log_variance[i, :, 0, 1] = -1.0

    (rows,) = [measured(change)["said"][MAIN]["certainty"]]
    assert len(rows) == 16
    depth = np.array(rows[-1]["ball_depth"])
    assert depth.shape == (BINS, 4)
    bin_of = int((1 - 1 / np.log(64)) / 2 * BINS)
    count = int((view().teacher["ball_weight"] > 0).sum())
    assert np.flatnonzero(depth[:, 0]).tolist() == [bin_of]
    nll = (0.25 * np.e - 1) / 2
    np.testing.assert_allclose(
        depth[bin_of] / count, [1, np.exp(-1), 0.25, nll], rtol=1e-3
    )
    joints = np.array(rows[-1]["joints_image"])
    assert joints[BINS // 2, 0] == joints[:, 0].sum() == 100 * 4 * 22
    assert joints[:, 2].sum() == pytest.approx(0, abs=1e-3)


def test_the_points_and_errors_are_those_of_the_training():
    """In the same units as ``calibration`` has them for the examples of the training."""
    e, own = view(), scorer()
    (record, kept), last = perfect(e, [CONDITIONS[1]], noisy), 15
    table = own.score("match_001", e, record, kept, [NONE])["said"][NONE]["certainty"]
    seen = View.of(own.cfg, own.fk, own.tables, e, own.stats, CPU)
    metres = scene_of(Scene(*(x[last] for x in kept.scenes())), own.stats, DOUBLES)
    end = own.stats.normalize(metres)
    spread = torch.from_numpy(kept.log_variance[last].astype(np.float32))
    share = ((spread - own.cfg.log_variance[0]) / np.ptp(own.cfg.log_variance)).double()
    x = Scored(Draw("first", 1, False, False, ((), ())), 1, 1.0, {}, end, share.logit())
    for (part, kind), found in errors_of(seen, x).items():
        points, variance, square, nll = np.sum(table[last][f"{part}_{kind}"], 0)
        assert points == len(found.square) > 0
        for a, b in (
            (variance, found.log_variance.exp()),
            (square, found.square),
            (nll, likelihood(found.square, found.log_variance)),
        ):
            assert a == pytest.approx(float(b.double().sum()), rel=1e-3)


def test_the_states_of_the_feet_are_counted():
    def change(i, node, kept):
        kept.feet[i, ..., STATES.index("still")] = 1
        kept.feet[i, :10, 0, 0, STATES.index("air")] = 2

    found = measured(change)["said"][MAIN]["feet"]
    # Every left foot stands. The right ones are in the air for a third of the time.
    assert found["still>still"] == 100 * 4 - 10 and found["still>air"] == 10
    assert found["air>still"] == 33 * 4 and found["air>air"] == 0


def test_the_sliding_of_the_teacher_is_no_known_state():
    e = view()
    record, kept = perfect(e, CONDITIONS)
    own = scorer()
    own.tables.feet = EveryFoot()
    with pytest.raises(ValueError, match="slides"):
        own.score("match_001", e, record, kept, [MAIN])


def test_what_the_head_says_of_the_contacts():
    at = {0: (SERVE, RETURN), 1: (FIRST, SECOND)}

    def change(i, node, kept):
        for kind, frames in at.items():
            apart = (TIME[:, None] - np.array(frames)) / RATE
            kept.logits[i, :, kind] = (4 - np.square(apart / 0.04) / 2).max(1)
        kept.logits[i, :, 2] = -9
        kept.hitter[i, :50, 1] = 5
        kept.hitter[i, 50:, 2] = 5

    said = measured(change)["said"][MAIN]["contacts"]["said"]
    for kind in ("shot", "bounce"):
        row = said[f"{kind}/0.5"]
        assert row["pairs_1"] == row["true"] == row["found_1"] == 2
    assert said["shot/0.5"]["hits_2"] == said["hitter"]["right"] == 2
    assert said["net/0.5"]["found_2"] == 0


def test_the_contacts_that_a_scene_shows():
    """Only those within the known times count. The players stand where they hit."""
    ball = path(TIME)
    wrists = np.full((len(TIME), 4, 2, 3), 50.0)
    for slot, frame in ((1, SERVE), (2, RETURN)):
        wrists[:, slot] = path([frame])[0] + [0.6, 0, 0]
    everyone: np.ndarray = np.ones((len(TIME), 4), bool)
    found = read_scene(TIME / RATE, ball, wrists, everyone)
    table = known()
    for kind, true in ((0, 2), (1, 2), (2, 0)):
        row = detections.count(found, table, kind, 0.3)
        assert (row["true"], row["pairs_1"]) == (true, true)
    assert detections.hitters(found, table)["right"] == 2
    assert KNOWN[0] < SERVE
    # Without the ones who have hit, the ball only bounces.
    nobody = read_scene(TIME / RATE, ball, wrists, ~everyone)
    assert detections.count(nobody, table, 0, 0.05)["found_2"] == 0


def test_other_players_or_times_are_refused():
    e = view()
    record, kept = perfect(e, CONDITIONS)
    for wrong in (dict(frames=99), dict(slots=[True, False, True, False])):
        with pytest.raises(ValueError, match="other players or times"):
            scorer().score("match_001", e, record | wrong, kept, [])
