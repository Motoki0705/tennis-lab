"""The errors of many scenes at once, against the score of one scene on the CPU."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.evaluation.metrics import score
from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.selfcorrect.errors import errors, truth_of
from src.tasks.mono_scene_fm.selfcorrect.network import present
from src.tasks.mono_scene_fm.selfcorrect.objective import on_court
from src.tasks.mono_scene_fm.selfcorrect.steps import of_the_errors, of_the_shape
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CENTRE,
    CPU,
    DOUBLES,
    SINGLES,
    Sticks,
    example,
    statistics_of,
    stick_figure,
)

SHARED = ("ball_m", "pelvis_m", "mpjpe_mm", "ball_px", "pelvis_px", "smpl22_px")
FRAMES = 7


def view(slots, **labels):
    """With every label that the score reads. One player has no pose for a while."""
    e = example(FRAMES, slots)
    weight = e.teacher["player_weight"].copy()
    weight[2:4, 0] = 0
    valid = weight.astype(bool)
    more = dict(
        player_weight=weight,
        player_smpl_valid=valid,
        body_camera_matches=np.ones(4, bool),
        player_kp_3d=np.zeros((FRAMES, 4, 17, 3), np.float32),
        player_kp_3d_vis=np.zeros((FRAMES, 4, 17), bool),
    )
    return replace(e, teacher=e.teacher | more | labels)


def near(e, seed: int, size: float) -> Scene:
    rng = torch.Generator().manual_seed(seed)
    return Scene(*(x + size * torch.randn(x.shape, generator=rng) for x in e.target()))


def changed_places(scene: Scene, order: list[int]) -> Scene:
    return Scene(scene.ball, scene.players[:, order], scene.static[order])


def at_once(e, scenes: list[Scene]):
    who = present(e.player_slots)
    truth = truth_of(e, e.player_slots, Sticks(), statistics_of(e).mean, CPU)
    own = [on_court(scene, who) for scene in scenes]
    many = Scene(*(torch.stack(x) for x in zip(*own, strict=True)))
    return errors(Sticks(), many, truth)


@pytest.mark.parametrize("slots", [DOUBLES, SINGLES])
def test_every_scene_gets_what_the_score_gives_it_alone(slots):
    e = view(slots)
    # Far enough for some points to be behind the camera, which counts in neither.
    scenes = [near(e, 0, 0.05), near(e, 1, 0.5), near(e, 2, 8.0)]
    if slots == DOUBLES:
        scenes += [
            changed_places(near(e, 3, 0.05), [1, 0, 2, 3]),
            changed_places(near(e, 4, 0.05), [1, 0, 3, 2]),
        ]
    found = at_once(e, scenes)
    truth = stick_figure(e.target())
    for i, scene in enumerate(scenes):
        expected = score(e, truth, stick_figure(scene))["metrics"]
        for key in SHARED:
            assert found[key][i].item() == pytest.approx(expected[key], rel=1e-5), key


@pytest.mark.parametrize("slots", [DOUBLES, SINGLES])
def test_the_parts_of_an_error_are_those_of_the_tables_of_the_steps(slots):
    """Of ``steps.py``, which has them for the main evaluation."""
    e = view(slots)
    mean = statistics_of(e)
    scenes = [near(e, seed, size) for seed, size in ((0, 0.05), (1, 0.5))]
    found = at_once(e, scenes)
    truth = stick_figure(e.target())
    body = SimpleNamespace(skeleton=stick_figure)
    for i, scene in enumerate(scenes):
        expected = of_the_errors(e, truth, stick_figure(scene))
        shapes = of_the_shape(e, truth, scene, None, body, mean)
        names = dict.fromkeys(expected.keys() & found.keys()) | dict(
            mpjpe_teacher_shape_mm="mpjpe_mm/teacher_shape",
            mpjpe_mean_shape_mm="mpjpe_mm/mean_shape",
        )
        assert found.keys() == names.keys()
        for key, other in names.items():
            value = (expected | shapes)[other or key]
            assert found[key][i].item() == pytest.approx(value, rel=1e-5), key


def test_what_the_camera_sees_is_apart_from_what_it_does_not():
    e = view(DOUBLES)
    target = e.target()
    centre = torch.tensor(CENTRE, dtype=torch.float32)
    away = torch.nn.functional.normalize(target.ball - centre, dim=-1)
    # Level and across the ray, as the camera looks along +Y.
    side = torch.nn.functional.normalize(
        torch.stack((away[:, 1], -away[:, 0], torch.zeros(FRAMES)), -1), dim=-1
    )
    found = at_once(
        e,
        [
            target._replace(ball=target.ball + 0.5 * away),
            target._replace(ball=target.ball - 0.5 * away),
            target._replace(ball=target.ball + 0.2 * side),
            target._replace(ball=target.ball + 0.4 * away + 0.3 * side),
        ],
    )
    for key, expected in dict(
        ball_m=[0.5, 0.5, 0.2, 0.5],
        ball_depth_m=[0.5, 0.5, 0, 0.4],
        ball_across_m=[0, 0, 0.2, 0.3],
        pelvis_depth_m=[0] * 4,
        mpjpe_mm=[0] * 4,
    ).items():
        assert found[key].tolist() == pytest.approx(expected, abs=1e-4), key
    # Along the ray nothing moves in the image.
    assert found["ball_px"][:2].tolist() == pytest.approx([0, 0], abs=1e-3)
    assert found["ball_px"][2] > 3


def test_the_part_of_the_shape_in_the_error_of_the_pose():
    e = view(DOUBLES)
    target = e.target()
    larger = target.static.clone()
    larger[:, 10] *= 1.2
    found = at_once(e, [target._replace(static=larger), near(e, 5, 0.1)])
    assert found["mpjpe_mm"][0] > 10
    assert found["mpjpe_teacher_shape_mm"][0].item() == pytest.approx(0, abs=1e-3)
    # The average player of the training is the same one, whatever was found.
    alone = at_once(e, [target])
    assert found["mpjpe_mean_shape_mm"][0] == alone["mpjpe_mean_shape_mm"][0] > 1


def test_no_label_is_no_error():
    e = view(DOUBLES, ball_weight=np.zeros(FRAMES, np.float32))
    found = at_once(e, [near(e, 0, 0.1), near(e, 1, 0.1)])
    for key, values in found.items():
        assert values.isnan().all() == key.startswith("ball"), key
