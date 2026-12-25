"""A pretrained detector adapted on match_001, from its windows to the scene checkpoint."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from src.tasks.ball_detection.data.selection import TrainingInputs
from src.tasks.ball_detection.data.windows.all_frames import AllFrameWindowConfig
from src.tasks.ball_detection.data.windows.dataset import (
    FrozenBallPackDataset,
    collate_pack_samples,
)
from src.tasks.ball_detection.inference.x3d_dpt import X3DDPTPredictor
from src.tasks.ball_detection.training.runtime.execution import CoordinateRuntime
from src.tasks.ball_detection.training.temporal.match_windows import (
    prepare_match_windows,
)
from src.tasks.ball_detection.training.temporal.packs import supervised_loss_sum
from src.tasks.ball_detection.training.temporal.runner import train_temporal_model
from src.tasks.ball_detection.training.temporal.scene_export import (
    export_scene_checkpoint,
)
from src.utils.checksum import dual_sha256
from tests.support.tasks.ball_detection.match_training import (
    CAMERAS,
    FRAMES,
    TABLE_FRAMES,
    TAUGHT_FRAMES,
    TrainingMatch,
    training_match,
)
from tests.support.tasks.ball_detection.temporal import (
    prepare_fixture,
    small_model,
    update_budget,
)

pytestmark = pytest.mark.integration
MODEL = replace(small_model("dpt"), encoder_variant="x3d_csn", temporal_mixing="depthwise3d")
TRAIN_VIEWS = {f"meiji/match_001/clip_000/{camera}" for camera in CAMERAS}
VAL_VIEWS = {f"meiji/match_001/clip_002/{camera}" for camera in CAMERAS}


@pytest.fixture(scope="module")
def match(tmp_path_factory: pytest.TempPathFactory) -> TrainingMatch:
    return training_match(tmp_path_factory.mktemp("match"))


@pytest.fixture(scope="module")
def windows(match: TrainingMatch, tmp_path_factory: pytest.TempPathFactory) -> Path:
    output: Path = tmp_path_factory.mktemp("windows") / "T32"
    counts = prepare_match_windows(
        match.dataset, match.timeline, output, config=AllFrameWindowConfig(32), pins=match.pins
    )
    # Estimated frames 10 and 101 of the table are unobserved; frame 20 is observed outside.
    assert counts["train"] == counts["val"] == dict(
        views=4, source_frames=4 * FRAMES, table_frames=4 * 81, observed_points=4 * 79,
        points_outside_image=4, taught_points=4 * 78, packs=4 * 3,
    )
    return output


@pytest.fixture(scope="module")
def parent(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The pretrained artifact of another dataset."""
    root = tmp_path_factory.mktemp("parent")
    prepared = prepare_fixture(root)
    train(prepared, root / "run", phase="pretrain", budget=update_budget(updates=1, warmup_updates=0))
    artifact = root / "run/weights-update-00000001.pt"
    return dict(initial_artifact=artifact, initial_artifact_sha256=dual_sha256(artifact), parent_update=1)


def train(prepared: Path, output: Path, **changes: Any) -> dict[str, Any]:
    options: dict[str, Any] = dict(
        architecture="dpt", phase="finetune", manifest=prepared / "train_T32.json",
        evaluation_manifest=prepared / "evaluation_T32.json", model_config=MODEL, output=output,
        budget=update_budget(updates=2, evaluation_interval=0), runtime=CoordinateRuntime(cpu_threads=1),
        device=torch.device("cpu"), augmentation=None, distance_px=20.0,
    )
    result: dict[str, Any] = train_temporal_model(**options | changes)
    return result


def test_only_observed_table_frames_inside_the_image_reach_the_loss(windows: Path) -> None:
    dataset = FrozenBallPackDataset(windows / "train_T32.json", split="train")
    taught: set[tuple[str, int]] = set()
    seen: set[tuple[str, int]] = set()
    for index in range(len(dataset)):
        batch = collate_pack_samples([dataset[index]])
        logits = torch.zeros((4, 32, 9, 16), requires_grad=True)
        loss, count = supervised_loss_sum(logits, batch, sigma_ratio=0.012, gamma=2.0)
        loss.backward()
        assert logits.grad is not None
        moved = logits.grad.abs().sum((2, 3)) > 0
        assert int(moved.sum()) == count
        for clip_id, frames, mask in zip(batch["clip_id"], batch["frame_indices"], moved, strict=True):
            seen.update((clip_id, int(frame)) for frame in frames)
            taught.update((clip_id, int(frame)) for frame in frames[mask])
    # The images of every native frame are still inputs.
    assert seen == {(view, frame) for view in TRAIN_VIEWS for frame in range(FRAMES)}
    assert taught == {(view, frame) for view in TRAIN_VIEWS for frame in TAUGHT_FRAMES}
    assert not {72, 74, 158} & {frame for _, frame in taught} and {71, 73, 159} <= set(TAUGHT_FRAMES)


def test_test_views_are_never_listed_or_opened(match: TrainingMatch, windows: Path) -> None:
    manifest = json.loads((windows / "train_T32.json").read_text())
    splits = {row["clip"]["clip_id"]: row["clip"]["split"] for row in manifest["clips"]}
    assert splits == dict.fromkeys(TRAIN_VIEWS, "train") | dict.fromkeys(VAL_VIEWS, "val")
    assert manifest["teacher_frames"]["clips"].keys() == splits.keys()
    # The fixture's test files fail their hash, as they would with a plan listing them.
    snapshot = manifest["inputs"]
    snapshot["selection"]["datasets"][0]["clip_ids"].append("meiji/match_001/clip_009/cam0")
    with pytest.raises(ValueError, match="clip_009"):
        TrainingInputs.reopen(snapshot)


def test_changed_teacher_frames_are_refused(windows: Path, tmp_path: Path) -> None:
    manifest = json.loads((windows / "train_T32.json").read_text())
    view = manifest["teacher_frames"]["clips"]["meiji/match_001/clip_000/cam0"]
    assert view == TABLE_FRAMES
    view[-1] = FRAMES - 2  # An even frame of the shifted half, as "every second frame" would take.
    changed = tmp_path / "train_T32.json"
    changed.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="teachers"):
        FrozenBallPackDataset(changed, split="train")
    del manifest["teacher_frames"]
    changed.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="teachers"):
        FrozenBallPackDataset(changed, split="train")


def test_other_data_needs_the_flag_and_leaves_no_run_without_it(
    windows: Path, parent: dict[str, Any], tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="must retain the pretrained snapshot"):
        train(windows, tmp_path / "refused", **parent)
    with pytest.raises(ValueError, match="Only fine-tuning"):
        train(windows, tmp_path / "refused", phase="pretrain", adapt_to_other_data=True)
    assert not (tmp_path / "refused").exists()


def test_adaptation_resumes_exactly_and_exports_its_last_weights(
    windows: Path, parent: dict[str, Any], tmp_path: Path
) -> None:
    whole, resumed = tmp_path / "whole", tmp_path / "resumed"
    train(windows, whole, adapt_to_other_data=True, **parent)
    train(windows, resumed, adapt_to_other_data=True, stop_after_update=1, **parent)
    with pytest.raises(ValueError, match="has not completed"):
        export_scene_checkpoint(resumed, tmp_path / "early.pt")
    first = resumed / "checkpoint-update-00000001.pt"
    with pytest.raises(ValueError, match="Resume recipe changed"):
        train(windows, resumed, resume=first)
    train(windows, resumed, adapt_to_other_data=True, resume=first)

    rows = [json.loads(line) for line in (whole / "train.jsonl").read_text().splitlines()]
    assert {pack.split(":")[0] for row in rows for pack in row["pack_ids"]} <= TRAIN_VIEWS
    assert all(row["teachers_by_kind"]["observed"] == row["valid_teachers"] for row in rows)
    assert not list(whole.glob("validation-*"))

    recipe = json.loads((whole / "run.json").read_text())["recipe"]
    origin, current = recipe["adaptation"]["origin"], recipe["adaptation"]["current"]
    assert origin["data"]["snapshot"]["digests"].keys() == {"web"}
    assert current["data"]["snapshot"]["digests"].keys() == {"meiji"}
    assert current["data"]["clips_by_split"] == dict(train=4, val=4)
    assert current["data"]["teacher_frames"]["frames"] == 8 * len(TABLE_FRAMES)
    assert origin["image_decode"] == current["image_decode"] == recipe["image_decode"]

    exports = []
    for run in (whole, resumed):
        report = export_scene_checkpoint(run, tmp_path / f"{run.name}.pt")
        assert report["sha256"] == dual_sha256(Path(report["checkpoint"])) and report["update"] == 2
        exports.append(X3DDPTPredictor.load_from_checkpoint(
            Path(report["checkpoint"]), device="cpu", image_size=(36, 64), frames=32, input_channels=5,
            normalize_imagenet=False, precision="fp32", subpixel_refine=True, compile_mode="off",
        ).model.state_dict())
    trained = torch.load(whole / "weights-update-00000002.pt", weights_only=True)["state_dict"]
    before = torch.load(parent["initial_artifact"], weights_only=True)["state_dict"]
    for key, value in trained.items():
        assert torch.equal(value, exports[0][key]) and torch.equal(value, exports[1][key]), key
    assert any(not torch.equal(trained[key], value) for key, value in before.items())
    with pytest.raises(FileExistsError):
        export_scene_checkpoint(whole, tmp_path / "whole.pt")
