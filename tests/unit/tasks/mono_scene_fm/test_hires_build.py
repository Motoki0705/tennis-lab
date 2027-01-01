"""E020 full-length paths, immutable input lineage and train/val boundaries."""

from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.ball import store as store_module
from src.tasks.mono_scene_fm.ball.hires import Peaks
from src.tasks.mono_scene_fm.ball.hires_build import build
from src.tasks.mono_scene_fm.ball.hires_run import checksum, identity, save
from src.tasks.mono_scene_fm.ball.hires_score import at_times
from src.tasks.mono_scene_fm.ball.store import DP_VERSION, BallStore
from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.scripts import flow
from src.tasks.mono_scene_fm.training import placement
from src.tasks.mono_scene_fm.training.data import VerifiedDataset, VerifiedExample
from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256


@pytest.fixture
def inputs(tmp_path: Path):
    video = FileRef(tmp_path / "video", "b" * 64)
    table = dict(frame=np.array([0, 2, 5]), pts=np.array([100, 2102, 5105]))
    rows = []
    for split in ("train", "val"):
        row = dict(
            file=split + ".npz", split=split, sha256="a" * 64, frames=3, num_frames=6
        )
        rows.append(row)
        peaks = Peaks.empty(6)
        peaks.valid[:, 0] = True
        peaks.score[:, 0] = 0.4
        peaks.uv[:, 0] = [150, 100]
        peaks.valid[2, 1] = True
        peaks.score[2, :2] = [0.9, 0.4]
        peaks.uv[2, 0] = [1500, 990]
        peaks.uv[2, 1] = [150, 100]
        save(
            tmp_path / split / f"{split}.npz",
            identity("a1024", video, row),
            peaks,
            True,
        )
    return SimpleNamespace(rows=rows, video=lambda row: video, read=lambda row: table)


def test_build_and_pin(tmp_path: Path, inputs, monkeypatch: pytest.MonkeyPatch) -> None:
    val, train, out = (tmp_path / k for k in ("val", "train", "full"))
    digest = build(inputs, val, train, out)
    with pytest.raises(ValueError):  # Only the pinned manifest is accepted.
        BallStore(inputs, out, version=DP_VERSION)
    monkeypatch.setattr(store_module, "DP_SHA", digest)
    store = BallStore(inputs, out, version=DP_VERSION)
    for row in inputs.rows:
        raw = tmp_path / row["split"] / row["file"]
        assert store.records[row["file"]]["detection_sha256"] == file_sha256(raw)
        table = inputs.read(row)
        actual = store.read(row, table).numpy()
        with np.load(raw) as z:
            np.testing.assert_array_equal(actual, at_times(z["dp"], table["frame"]))
        assert (actual[:, 2] == np.float32(0.4)).all()
    subset = tmp_path / "audit"
    monkeypatch.setattr(store_module, "DP_SHA", build(inputs, val, None, subset))
    assert (
        len(BallStore(inputs, subset, version=DP_VERSION, val_only=True).records) == 1
    )
    with pytest.raises(ValueError, match="manifest"):
        BallStore(inputs, subset, version=DP_VERSION)


@pytest.mark.parametrize(
    "fault", ["extra", "missing", "method", "dp", "content", "prefix"]
)
def test_fail_closed(tmp_path: Path, inputs, fault: str) -> None:
    val, train, out = (tmp_path / k for k in ("val", "train", "full"))
    raw = train / "train.npz"
    if fault == "extra":
        (val / "extra.npz").touch()
    elif fault == "missing":
        raw.unlink()
    elif fault == "prefix":
        inputs.rows[0]["num_frames"] = 7
    else:
        with np.load(raw) as z:
            data = dict(z)
        if fault == "method":
            data["method"] = np.asarray("a768")
        else:
            data["dp"] = data["top"]
        if fault != "content":
            del data["sha256"]
            data["sha256"] = checksum(data)
        np.savez(raw, **data)
    with pytest.raises(ValueError):
        build(inputs, val, train, out)
    assert not out.exists()


def test_pinned_training_and_host_evaluation_use_the_same_dp(
    tmp_path, inputs, monkeypatch
):
    name = "e020-vjepa-a1024"
    cfg = experiments()[name]
    inputs.inputs = tmp_path / "inputs"
    digest = build(inputs, tmp_path / "val", tmp_path / "train", tmp_path / DP_VERSION)
    monkeypatch.setattr(store_module, "DP_SHA", digest)
    grid = torch.ones(8, dtype=torch.bfloat16)
    file: Any = SimpleNamespace(shape=(8,), elements=8, packed=None, open=lambda: grid)

    def verify(
        source,
        roots,
        teacher,
        *,
        specs,
        skeleton,
        ball_2d,
        ball_version,
        smoke,
        teacher_version,
    ):
        assert teacher_version is None
        assert ball_version == DP_VERSION and skeleton and ball_2d and not smoke
        train, val = [
            VerifiedExample(row, source.read(row), {}, (file,)) for row in source.rows
        ]
        data = VerifiedDataset(
            [train],
            [val],
            {"skeleton_sha256": "fake"},
            specs,
            torch.zeros(2 * (3 * 4 * 17 * 4 + 21)),
        )
        return data.with_ball(source, ball_version)

    region = SimpleNamespace(elements=8, tensor=lambda: grid)
    monkeypatch.setattr(flow, "gpu_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(placement, "VideoInputs", lambda _: inputs)
    monkeypatch.setattr(placement, "verify_dataset", verify)
    monkeypatch.setattr(placement, "shared_feature_directory", lambda _: tmp_path)
    monkeypatch.setattr(placement, "budget", lambda *_: {})
    monkeypatch.setattr(placement, "share_train", lambda *_: nullcontext((region, 0.0)))
    monkeypatch.setattr(placement, "register", lambda *_: nullcontext(0.0))
    with ExitStack() as resources:
        _, group = placement.prepare_group(
            [name], "match001-v1", "pinned", timing=False, resources=resources
        )
        with group[name].worker(torch.device("cpu")) as (train, _):
            host = group[name].verified.open()
            assert train.bind(cfg) == host.bind(cfg) == cfg
            assert train.identity["ball_sha256"] == digest
            assert train.train[0].ball_2d[:, 2].eq(0.4).all()
            torch.testing.assert_close(train.val[0].ball_2d, host.val[0].ball_2d)
            with pytest.raises(ValueError, match="Ball configuration"):
                host.bind(experiments()["e013-vjepa-fm"])
