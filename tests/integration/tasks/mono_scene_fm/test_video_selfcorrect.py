"""One video outside every dataset through E035, after its own training and evaluation.

The versions, the training, the evaluation and the job for the video are the real ones, on
small files and the CPU. See ``selfcorrect/test_job.py`` for what is replaced.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.evaluation.postprocess import load_prediction
from src.tasks.mono_scene_fm.selfcorrect import sampler
from src.tasks.mono_scene_fm.selfcorrect.config import NAME
from src.tasks.mono_scene_fm.selfcorrect.objective import on_court
from src.tasks.mono_scene_fm.selfcorrect.score import REGISTERED
from src.tasks.mono_scene_fm.training.saving import LAST
from src.tasks.mono_scene_fm.video import selfcorrect
from src.tasks.mono_scene_fm.video.source import prepare
from src.utils.io import save_json
from tests.integration.tasks.mono_scene_fm.selfcorrect.test_job import (
    OTHER_RUN,
    RUN,
    host,
    world,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import CPU, SINGLES
from tests.unit.tasks.mono_scene_fm.test_video import court, movie

__all__ = ["host", "world"]  # the fixtures
SEEDS = [0, 3]


@pytest.fixture
def directory(tmp_path):
    """Only the video and its calibration: no detection was ever made."""
    made = tmp_path / "video"
    record = prepare(movie(tmp_path / "small.mp4"), made)
    save_json(dict(court(), source_sha256=record["source_sha256"]), made / "court.json")
    return made


@pytest.fixture
def evaluated(host, directory):
    host.start(RUN, "train")
    evaluation = host.start(OTHER_RUN, "evaluate", RUN)
    pixels = torch.from_numpy(selfcorrect.open_video(directory, 1).pixels)
    grids = host.extraction.grids
    like = next(iter(grids.values()))
    rng = torch.Generator().manual_seed(5)
    grids[host.extraction.key(pixels)] = torch.randn(
        6, *like.shape[1:], generator=rng
    ).bfloat16()
    return SimpleNamespace(host=host, evaluation=evaluation, pixels=pixels)


def test_the_video_gets_the_scored_weights_and_every_seed(
    evaluated, directory, tmp_path, monkeypatch
):
    seen = []
    real = sampler.SceneNetwork.forward

    def spy(self, state, times, video, slots, **rest):
        seen.append((state, float(times[0]), slots))
        return real(self, state, times, video, slots, **rest)

    monkeypatch.setattr(sampler.SceneNetwork, "forward", spy)
    output = tmp_path / "scenes"
    output.mkdir()

    def run():
        return selfcorrect.run(
            directory, evaluated.evaluation, SEEDS, output, per_side=1, device=CPU
        )

    found = run()
    assert found == json.loads((output / "summary.json").read_text())
    record = json.loads((evaluated.evaluation / "summary.json").read_text())
    assert found["checkpoint_sha256"] == record["source_sha256"]
    assert found["generation_weights"] == "ema 0.999" and found["frames"] == 12

    # The view of the evaluation comes out the same, bit for bit.
    check = found["check"]
    assert check["passed"] and check["features"]["same_bits"]
    assert check["scene"] and all(x["identical"] for x in check["scene"].values())

    # Then two seeds of the video: sixteen steps, three drawings, two players.
    made = found["models"][NAME]
    assert made["sampler"] == REGISTERED.name == "steps-16-draw-every-4"
    assert made["calls"]["network"] == 16 and made["calls"]["drawing"] == 3
    own = seen[-32:]
    assert [s for _, s, _ in own[:16]] == [k / 16 for k in range(16)]
    assert all(slots == SINGLES for *_, slots in own)
    stats = torch.load(
        evaluated.evaluation.parents[1] / RUN / "result-files" / LAST, weights_only=True
    )
    for i, seed in enumerate(SEEDS):
        # The empty slots hold the mean, and the noise is where the path began.
        scene = load_prediction(output / NAME / f"seed{seed}.npz", 12)
        for part in (scene.players[:, [1, 3]], scene.static[[1, 3]]):
            assert torch.isfinite(part).all()
        torch.testing.assert_close(
            scene.players[:, [1, 3]], stats["mean"][1][[1, 3]].expand(12, 2, 135)
        )
        first = np.load(output / NAME / f"noise{seed}.npy")
        state = own[16 * i][0]
        np.testing.assert_allclose(first, (state.ball[0] * stats["std"][0]).numpy())
        assert on_court(scene, [0, 2]).players.std() > 0
    assert made["predictions"].keys() == {f"seed{s}.npz" for s in SEEDS}


def test_another_encoder_is_told_after_the_scenes_are_saved(
    evaluated, directory, tmp_path
):
    evaluated.host.extraction.scale = 1.1
    output = tmp_path / "scenes"
    output.mkdir()
    with pytest.raises(SystemExit, match="is not what the evaluation had"):
        selfcorrect.run(
            directory, evaluated.evaluation, [0], output, per_side=1, device=CPU
        )
    check = json.loads((output / "summary.json").read_text())["check"]
    # The scene of the check starts from the stored features, so it alone is the same.
    assert not check["features"]["passed"]
    assert all(x["identical"] for x in check["scene"].values())
    assert (output / NAME / "seed0.npz").exists()


def test_other_records_stop_before_anything_is_made(evaluated, directory, tmp_path):
    record = json.loads((evaluated.evaluation / "summary.json").read_text())
    for change, message in (
        (dict(experiment="e035-smoke"), "Not an evaluation"),
        (dict(stage="train"), "Not an evaluation"),
        (dict(generation_weights="ema 0.9999"), "used ema 0.9999"),
        (dict(source_sha256="0" * 64), "SHA"),
    ):
        save_json(record | change, evaluated.evaluation / "summary.json")
        with pytest.raises(ValueError, match=message):
            selfcorrect.run(
                directory, evaluated.evaluation, [0], tmp_path, per_side=1, device=CPU
            )
    assert not (tmp_path / NAME).exists()
