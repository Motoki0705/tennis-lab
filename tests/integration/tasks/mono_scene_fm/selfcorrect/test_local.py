"""Beside the server: the same generations, from the videos and the finished weights."""

import pytest
import torch

from src.tasks.mono_scene_fm.allmatch.inputs import AllMatchInputs
from src.tasks.mono_scene_fm.selfcorrect import job, local
from src.tasks.mono_scene_fm.selfcorrect.config import NAME
from src.tasks.mono_scene_fm.selfcorrect.run import Parts
from src.tasks.mono_scene_fm.selfcorrect.score import LASTING
from src.utils.io import load_json
from tests.integration.tasks.mono_scene_fm.selfcorrect.test_job import (
    PLAIN,
    RUN,
    Sticks,
    host,
    world,
)

__all__ = ["host", "world"]  # the fixtures


@pytest.fixture
def here(host, world, tmp_path):
    """What a run of ``local`` needs, after a training of the same data."""
    host.patch.setattr(job, "check_first", lambda *_: dict(passed=True))
    trained = host.start(RUN, "train", NAME)
    (row,) = (r for r in world.source.rows if r["split"] == "val" and r["match"] == "match_001")
    for name, value in dict(
        CAMERA=row["camera"],
        Body=job.Body,
        load=lambda: host.settings[0],
    ).items():
        host.patch.setattr(local, name, value)
    host.patch.setattr(
        job,
        "parts_from",
        lambda _, __, film, ___: Parts(Sticks(), host.encoder, film, host.extraction),
    )
    (weights,) = trained.rglob("last.ckpt")

    def run():
        return local.run(
            inputs=world.root / "v1",
            versions=world.root / "nfs",
            videos=tmp_path,
            weights=weights,
            checkpoints=tmp_path,
            cache=tmp_path,
            output=tmp_path / "here",
            device=torch.device("cpu"),
        )

    return run


def test_it_makes_what_the_job_makes(host, here, tmp_path):
    there = host.start("20261231T000000Z-00ab", "evaluate", NAME, RUN, "lasting")
    result = here()

    def errors(output, sampler):
        rows = load_json(output / sampler.name / "match_001/views.json")
        return [{k: v for k, v in r.items() if k != "seconds"} for r in rows]

    for sampler in LASTING:
        assert errors(tmp_path / "here", sampler) == errors(there, sampler)
    assert [*result["sets"]] == ["match_001"]
    summary = load_json(tmp_path / "here/summary.json")
    (found,) = summary["encoded_beside_stored"]
    assert found["same_bits"] and found["name"] in summary["views"]
    assert "選ぶのにも、採用にも使わない" in (tmp_path / "here/local.md").read_text()


def test_other_pixels_or_no_stored_grid(host, here, world, tmp_path):
    """Pixels have to be right. A grid that is not at hand is no error."""
    for grid in (world.root / "nfs" / PLAIN).rglob("*.safetensors"):
        grid.unlink()
    real = AllMatchInputs.decode
    host.patch.setattr(AllMatchInputs, "decode", lambda *a: real(*a) + 1)
    with pytest.raises(ValueError, match="other pixels than were stored"):
        here()
    host.patch.setattr(AllMatchInputs, "decode", real)
    (tmp_path / "here").rmdir()
    here()
    assert load_json(tmp_path / "here/summary.json")["encoded_beside_stored"] == []
