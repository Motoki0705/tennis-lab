"""Real reader through shared packs, evaluation windows and identity checks."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.tasks.ball_detection.data.windows.dataset import (
    FrozenBallPackDataset,
    FrozenBallWindowDataset,
    collate_pack_samples,
    collate_window_samples,
)
from src.tasks.ball_detection.scripts import prepare_data
from tests.support.tasks.ball_detection.temporal import prepare_fixture
from tests.support.tasks.ball_detection.training_data import tracknet


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return Path(prepare_fixture(tmp_path_factory.mktemp("temporal")))


def test_all_lengths_score_the_identical_known_frame_set_exactly_once(
    prepared: Path,
) -> None:
    for t in (32, 64, 128):
        ds = FrozenBallWindowDataset(prepared / f"evaluation_T{t}.json", split="val")
        owned = [
            int(frame)
            for row in (ds[index] for index in range(len(ds)))
            for frame in row["frame_indices"][row["score_mask"]]
        ]
        assert owned == list(range(144))
        assert ds.windows[-1][1] == 144 - t
        assert ds.manifest["summaries"]["val"]["counts"]["scored_frames"] == 144


def test_pack_partition_and_all_frame_masks_pts_rgb_match_annotations(
    prepared: Path,
) -> None:
    for t in (32, 64, 128):
        packs = FrozenBallPackDataset(prepared / f"train_T{t}.json", split="train")
        assert len(packs) == 3
        samples = packs[0]
        batch = collate_pack_samples([samples, samples])
        assert batch["pack_offsets"] == (0, 128 // t, 256 // t)
        assert batch["pts"].flatten().tolist() == list(range(128)) * 2
        assert (
            batch["label_kind"].flatten().tolist()
            == ([1] * 40 + [2] * 32 + [3] * 24 + [1] * 32) * 2
        )
        assert torch.equal(batch["position_valid"], batch["label_kind"] == 1)
        assert batch["heatmap_valid"].all() and not batch["owner_mask"].any()
        assert (
            batch["heatmap_weight"].sum() == 256
            and batch["position_weight"].sum() == 144
        )
        torch.testing.assert_close(batch["uv"][0, 0], torch.tensor([10 / 23, 12 / 23]))
        assert batch["timestamps"][0, 1] == pytest.approx(1 / 30)
        assert batch["rgb"][0, 0, :, 0, 0].tolist() == pytest.approx(
            [200, 30, 11], abs=2
        )
        assert len(packs[-1]) == 128 // t
        assert sum(int(child["position_valid"].sum()) for child in packs[-1]) == 1
        if t < 128:
            with pytest.raises(ValueError, match="every declared child"):
                collate_pack_samples([samples[:-1]])


def test_packed_jpeg_retains_every_frame_and_collates_dynamic_t(prepared: Path) -> None:
    path = prepared / "train_T64.json"
    raw = FrozenBallWindowDataset(path, split="train")[0]
    ds = FrozenBallWindowDataset(path, split="train", jpeg_decoder="nvjpeg")
    encoded = ds[0]
    batch = collate_window_samples([encoded, ds[1]])
    assert batch["image_shape"] == (2, 64, 3, 24, 24)
    for key in ("uv", "timestamps", "position_valid", "heatmap_valid", "frame_indices"):
        torch.testing.assert_close(encoded[key], raw[key], atol=0, rtol=0)
    offset = 0
    for i, n in enumerate(encoded["jpeg_lengths"]):
        bgr = cv2.imdecode(
            encoded["jpeg"][offset : offset + n].numpy(), cv2.IMREAD_COLOR
        )
        assert bgr is not None
        np.testing.assert_array_equal(
            raw["rgb"][i].numpy(), bgr[..., ::-1].transpose(2, 0, 1)
        )
        offset += n
    assert offset == len(encoded["jpeg"])
    with pytest.raises(ValueError, match="image representation"):
        collate_window_samples([raw, encoded])


def test_corrupt_or_unpublished_window_plans_fail_before_images(
    prepared: Path, tmp_path: Path
) -> None:
    path = tmp_path / "train.json"
    raw = json.loads((prepared / "train_T32.json").read_text())
    raw["summaries"]["train"]["training_packs_sha256"] = "a" * 64
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="packs"):
        FrozenBallWindowDataset(path, split="train")
    raw["inputs"]["digests"]["web"] = "a" * 64
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="digest"):
        FrozenBallWindowDataset(path, split="train")
    (tmp_path / "PREPARATION_INCOMPLETE").touch()
    with pytest.raises(ValueError, match="incomplete"):
        FrozenBallWindowDataset(path, split="train")


def test_prepare_cli_pins_inputs_without_copying_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    tracknet(root, ["train", "val"], ["observed"] * 129)
    files = {f: f.stat() for f in root.rglob("*") if f.is_file()}
    config = tmp_path / "selection.yaml"
    config.write_text(
        "datasets: [{name: tracknet, root: ball_detection/tracknet}]\nteacher: observed_only\nsource_weights: null\n"
    )
    output = tmp_path / "windows"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_data",
            "--config",
            str(config),
            "--data-root",
            str(root),
            "--output",
            str(output),
        ],
    )
    prepare_data.main()
    assert len(list(output.glob("*.json"))) == 6 and not list(output.rglob("*.bin"))
    for f, stat in files.items():
        assert (stat.st_mtime_ns, stat.st_nlink) == (
            f.stat().st_mtime_ns,
            f.stat().st_nlink,
        )
    ds = FrozenBallWindowDataset(output / "train_T32.json", split="train")
    assert len(ds) == 8
    ds.verify_image_files(1)
    shard = ds.targets["tracknet/train/clip"].images[0].path
    shard.write_bytes(shard.read_bytes() + b"X")
    with pytest.raises(ValueError, match="Verified file changed"):
        ds[0]


def test_lazy_window_verifies_same_size_shard_before_first_decode(tmp_path: Path) -> None:
    prepared = prepare_fixture(tmp_path)
    path = prepared / "train_T32.json"
    ds = FrozenBallWindowDataset(path, split="train")
    refs = ds.targets[ds.records[0]["clip"]["clip_id"]].images
    shard = refs[0].path
    first, other = next((a, b) for a, b in zip(refs[:-1], refs[1:], strict=True) if a.length == b.length
                        and a.read_jpeg() != b.read_jpeg())
    # An intact, decodable frame of the same length replaces its neighbour before open.
    with shard.open("r+b") as stream:
        stream.seek(first.offset)
        stream.write(other.read_jpeg())
    for decoder in ("opencv", "nvjpeg"):
        reopened = FrozenBallWindowDataset(path, split="train", jpeg_decoder=decoder)
        assert reopened[-1]["clip_id"] != ds.records[0]["clip"]["clip_id"]
        with pytest.raises(ValueError, match="checksum mismatch"):
            reopened[0]
        with pytest.raises(ValueError, match="checksum mismatch"):
            reopened.verify_image_files(1)
