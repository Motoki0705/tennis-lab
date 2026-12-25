"""Three-camera examples enter the updates without moving anything of the match."""

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.configuration.experiments import CONFIGS, experiments
from src.tasks.mono_scene_fm.models.state import Scene, Statistics
from src.tasks.mono_scene_fm.models.transformer import Velocity
from src.tasks.mono_scene_fm.multiview.data import recordings, use_of
from src.tasks.mono_scene_fm.multiview.score import tables
from src.tasks.mono_scene_fm.training.data import Example
from src.tasks.mono_scene_fm.training.objective import flow_loss
from src.tasks.mono_scene_fm.training.runner import example_index

MATCH, WEB, MEIJI = 176, 27, 96


def test_runs_without_the_recordings_keep_their_recorded_sequence() -> None:
    # Computed with cc35a3975, before the three-camera pool existed.
    match = [example_index(i, (MATCH, 0, 0), None, 42) for i in range(8)]
    assert match == [6, 143, 168, 92, 70, 133, 76, 105]
    web = [example_index(i, (MATCH, WEB, 0), None, 42) for i in range(12)]
    assert web == [182, 6, 143, 168, 92, 70, 133, 198, 76, 179, 105, 78]


@pytest.mark.parametrize("web", [0, WEB])
@pytest.mark.parametrize("mix", [(3, 1), (2, 1), (5, 3)])
def test_the_other_updates_still_follow_the_old_sequence(
    web: int, mix: tuple[int, int]
) -> None:
    sizes = (MATCH, web, MEIJI)
    block = sum(mix)
    order = [example_index(i, sizes, mix, 42) for i in range(MEIJI * block)]
    first = MATCH + web  # the pool of the recordings comes last
    for i in range(0, len(order), block):
        assert sum(j >= first for j in order[i : i + block]) == mix[1]
    kept = [j for j in order if j < first]
    old = [example_index(i, (MATCH, web, 0), None, 42) for i in range(len(kept))]
    assert kept == old
    # Every view of every training clip appears once before any is repeated.
    drawn = [j - first for j in order if j >= first]
    for i in range(0, len(drawn), MEIJI):
        assert sorted(drawn[i : i + MEIJI]) == list(range(MEIJI))


def test_a_share_without_examples_is_refused() -> None:
    for sizes, mix in (((MATCH, 0, 0), (3, 1)), ((MATCH, 0, MEIJI), None)):
        with pytest.raises(ValueError, match="disagree"):
            example_index(0, sizes, mix, 42)


def test_the_teacher_of_an_empty_slot_never_reaches_the_loss() -> None:
    cfg = experiments()["e003c"].model_copy(
        update=dict(width=16, layers=2, heads=2, features=(), dropout=0.0)
    )
    torch.manual_seed(0)
    model = Velocity(cfg)
    # The last layer starts at zero, which would hide a leak through attention.
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    frames = 3
    grid = torch.randn(2, 14, 24, 2048)
    k: np.ndarray = np.arange(frames)
    table = dict(frame=k, K=np.diag([400.0, 400, 1]), R=np.eye(3), t=np.ones(3) * 9)
    weight: np.ndarray = np.zeros((frames, 4), np.float32)
    weight[:, [0, 3]] = 1
    one = torch.ones(())
    stats = Statistics(
        Scene(torch.zeros(3), torch.zeros(4, 135), torch.zeros(4, 11)),
        Scene(torch.ones(3), torch.ones(4, 135), torch.ones(4, 11)),
        one.expand(2, 3),
    )

    def losses(fill: float, slots: tuple[bool, bool, bool, bool] | None) -> dict:
        players = torch.zeros(frames, 4, 135)
        players[..., 3:] = torch.tensor([1.0, 0, 0, 0, 1, 0]).repeat(22)
        players[:, 1:3, 0] = fill
        static = torch.ones(4, 11)
        static[1:3] += abs(fill)
        teacher = Scene(torch.zeros(frames, 3), players, static).arrays()
        teacher.update(
            player_weight=weight,
            player_pelvis_weight=weight,
            ball_weight=np.ones(frames, np.float32),
        )
        row = dict(clip="video_000-clip_001", camera="cam0")
        example = Example(row, table, teacher, grid, player_slots=slots)
        rng = torch.Generator().manual_seed(1)
        return flow_loss(model, example, stats, rng)

    slots = (True, False, False, True)
    a, b = losses(0, slots), losses(50, slots)
    assert all(torch.equal(a[key], b[key]) for key in a)
    # Without the occupancy, the invented players would change the real ones.
    assert not torch.equal(losses(0, None)["total"], losses(50, None)["total"])


def test_a_position_without_a_pose_teaches_only_the_pelvis() -> None:
    """Every loss of the mixed runs. The held pose of such a time is not a teacher."""
    cfg = experiments()["e003c"].model_copy(
        update=dict(
            width=16,
            layers=2,
            heads=2,
            features=(),
            dropout=0.0,
            loss="split",
            temporal_weight=0.5,
            projection_weight=0.5,
            fk_weight=40.0,
        )
    )
    model = Velocity(cfg)
    # The noisy input holds the pose of such a time too. Here only the masks count.
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    frames = 4
    grid = torch.randn(2, 14, 24, 2048)
    k: np.ndarray = np.arange(frames)
    table = dict(frame=k, K=np.diag([400.0, 400, 1]), R=np.eye(3), t=np.ones(3) * 9)
    pose: np.ndarray = np.ones((frames, 4), np.float32)
    pose[2, 1] = 0
    one = torch.ones(())
    stats = Statistics(
        Scene(torch.zeros(3), torch.zeros(4, 135), torch.zeros(4, 11)),
        Scene(torch.ones(3), torch.ones(4, 135), torch.ones(4, 11)),
        one.expand(2, 3),
    )

    class Limbs(torch.nn.Module):
        def relative(self, scene: Scene) -> torch.Tensor:
            return scene.players[..., 3:69].unflatten(-1, (22, 3))

    model.fk = cast(Any, Limbs())

    def losses(position: bool, moved: float, turned: float) -> dict[str, torch.Tensor]:
        players = torch.zeros(frames, 4, 135)
        players[..., 3:] = torch.tensor([1.0, 0, 0, 0, 1, 0]).repeat(22)
        players[2, 1, :3] += moved
        players[2, 1, 3:] += turned
        teacher = Scene(torch.zeros(frames, 3), players, torch.ones(4, 11)).arrays()
        weight = pose.copy()
        weight[2, 1] = position
        teacher.update(
            player_weight=pose,
            player_pelvis_weight=weight,
            ball_weight=np.ones(frames, np.float32),
        )
        row = dict(clip="video_000-clip_001", camera="cam0")
        example = Example(row, table, teacher, grid)
        rng = torch.Generator().manual_seed(1)
        return flow_loss(model, example, stats, rng)

    before, held = losses(True, 0, 0), losses(True, 0, 0.3)
    assert before.keys() >= {"body", "temporal", "fk", "projection_pelvis"}
    assert all(torch.equal(before[key], held[key]) for key in before)
    moved = losses(True, 0.4, 0)
    changed = {key for key in before if not torch.equal(before[key], moved[key])}
    assert changed == {"pelvis", "projection_pelvis", "total"}
    hidden, away = losses(False, 0, 0), losses(False, 0.4, 0.3)
    assert all(torch.equal(hidden[key], away[key]) for key in hidden)


def test_run_names_say_that_the_recordings_were_used(tmp_path: Path) -> None:
    doc = json.loads((CONFIGS / "experiments.json").read_text())
    recipe, keys, seed, base = doc["runs"]["e029-vjepa-comb"]
    path = tmp_path / "experiments.json"

    def read(name: str, **settings: object) -> dict:
        doc["runs"] = {name: [recipe, keys, seed, base | settings]}
        path.write_text(json.dumps(doc))
        configurations: dict = experiments(path)
        return configurations

    used = dict(meiji_version="meiji3-fm-v1", meiji_mix=[3, 1], updates=40000)
    cfg = read("e029-meiji", **used)["e029-meiji"]
    assert cfg.meiji_mix == (3, 1) and cfg.updates == 40000
    # Saved settings of all other runs stay as they were.
    old = read("e029-vjepa-comb")["e029-vjepa-comb"].model_dump()
    assert not {"meiji_version", "meiji_mix"} & old.keys()
    for name, settings in (
        ("e029-other", used),
        ("e029-meiji", {}),
        ("e029-meiji", {k: v for k, v in used.items() if k != "updates"}),
        ("e029-meiji", {k: v for k, v in used.items() if k != "meiji_mix"}),
        ("e029-meiji", used | dict(meiji_mix=[3, 0])),
    ):
        with pytest.raises(ValueError):
            read(name, **settings)


def test_scores_never_mix_training_and_validation_recordings() -> None:
    assert recordings("train") == ["video_000", "video_001"]
    assert use_of("video_002-clip_011") == "val"
    with pytest.raises(KeyError):
        use_of("video_003-clip_000")
    rows = [
        dict(clip=clip, camera=camera, metrics=dict(ball_m=value))
        for clip, camera, value in (
            ("video_000-clip_001", "cam0", 1.0),
            ("video_000-clip_001", "cam1", 3.0),
            ("video_001-clip_004", "cam0", 6.0),
            ("video_002-clip_001", "cam0", 100.0),
        )
    ]
    found = tables(rows)["by_use"]
    assert found["train"]["mean"] == dict(ball_m=4.0)
    assert found["train"]["by_camera"]["cam0"] == dict(ball_m=3.5)
    assert found["val"]["mean"] == dict(ball_m=100.0)
    assert found["val"]["recordings"] == ["video_002"]
    assert set(tables(rows[:3])["by_use"]) == {"train"}
