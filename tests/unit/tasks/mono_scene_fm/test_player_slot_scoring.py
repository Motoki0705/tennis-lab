"""Singles leave two canonical slots empty. Neither side of them may be scored."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.evaluation.body import Motion
from src.tasks.mono_scene_fm.evaluation.metrics import score
from src.tasks.mono_scene_fm.models.transformer import PlayerSlots
from src.tasks.mono_scene_fm.training.data import Example
from src.tasks.mono_scene_fm.visualization import replay

FRAMES = 4
SINGLES: PlayerSlots = (False, True, True, False)


def sample(slots: PlayerSlots | None) -> tuple[Example, Motion, Motion]:
    """Slot 2 is predicted 3 m off, slot 3 is 1 m off. Slot 2 lacks one frame."""
    valid: np.ndarray = np.zeros((FRAMES, 4), bool)
    valid[:, 1:3] = True
    valid[3, 1] = False
    pelvis = np.zeros((FRAMES, 4, 3))
    pelvis[:, 1, 0], pelvis[:, 2, 0] = 2.0, -1.0
    truth = Motion(
        np.zeros((FRAMES, 3)),
        pelvis,
        np.tile(np.eye(3), (FRAMES, 4, 1, 1)),
        np.zeros((FRAMES, 4, 22, 3)),
        np.repeat(pelvis[:, :, None], 17, axis=2),
    )
    teacher = dict(
        ball_weight=np.ones(FRAMES, np.float32),
        player_smpl_valid=valid,
        player_kp_3d=truth.coco,
        player_kp_3d_vis=np.repeat(valid[..., None], 17, axis=2),
        body_camera_matches=np.array([True, False, True, False]),
    )
    table = dict(
        frame=np.arange(FRAMES),
        K=np.diag([100.0, 100.0, 1.0]),
        R=np.eye(3),
        t=np.array([0.0, 0.0, 10.0]),
    )
    row = dict(clip="a", camera="cam1")
    example = Example(row, table, teacher, torch.empty(0), player_slots=slots)
    guess = pelvis.copy()
    guess[:, 1, 1], guess[:, 2, 1] = 3.0, 1.0
    guess[:, 0] = pelvis[:, 1]  # The empty neighbour happens to fit the player better.
    guess[:, 3] = 1000.0
    prediction = replace(
        truth, pelvis=guess, coco=np.repeat(guess[:, :, None], 17, axis=2)
    )
    return example, truth, prediction


def test_only_occupied_slots_enter_means_coverage_and_correspondence() -> None:
    result = score(*sample(SINGLES), development=True)
    metrics = result["metrics"]
    assert result["order"] == [0, 1, 2, 3]
    assert metrics["pelvis_m"] == pytest.approx((3 * 3 + 4 * 1) / 7)
    assert metrics["player_coverage"] == metrics["coco17_coverage"] == 7 / 8
    assert metrics["id_switches"] == 0
    assert result["body_match"]["pelvis_m"] == pytest.approx(1)
    assert result["body_match"]["player_coverage"] == 1
    assert result["body_other"]["pelvis_m"] == pytest.approx(3)
    assert result["body_other"]["player_coverage"] == 3 / 4


def test_generated_values_of_empty_slots_change_nothing() -> None:
    example, truth, prediction = sample(SINGLES)
    pelvis, coco = prediction.pelvis.copy(), prediction.coco.copy()
    pelvis[:, [0, 3]] = [[5.0, -7.0, 2.0], [-40.0, 3.0, 9.0]]
    coco[:, [0, 3]] = -20.0
    changed = replace(prediction, pelvis=pelvis, coco=coco)
    assert score(example, truth, changed, development=True) == score(
        example, truth, prediction, development=True
    )


def test_four_occupied_slots_equal_the_unmasked_doubles_score() -> None:
    masked = score(*sample((True, True, True, True)), development=True)
    assert masked == score(*sample(None), development=True)
    assert masked["order"] == [1, 0, 2, 3]  # Doubles may still swap within a side.


def test_a_teacher_player_in_an_empty_slot_is_rejected() -> None:
    with pytest.raises(ValueError, match="occupied slots"):
        score(*sample((True, False, True, False)))


@pytest.mark.parametrize("slots", [SINGLES, None])
def test_the_movie_shows_the_player_that_was_scored(
    slots: PlayerSlots | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    example, truth, prediction = sample(slots)
    drawn = []

    def watch(image: np.ndarray, motion: Motion, *_: object) -> None:
        drawn.append(motion.pelvis)

    monkeypatch.setattr(replay, "draw", watch)
    frames: np.ndarray = np.zeros((FRAMES, 448, 768, 3), np.uint8)
    replay.replay(example, frames, truth, prediction, tmp_path)
    order = score(example, truth, prediction)["order"]
    assert order == ([0, 1, 2, 3] if slots else [1, 0, 2, 3])
    expected = {truth.pelvis.tobytes(), prediction.pelvis[:, order].tobytes()}
    assert {pelvis.tobytes() for pelvis in drawn} == expected
