"""Positive labels at the last pixel centre and in the remaining image strip."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.tasks.ball_detection.data.augmentation.spatial import BallDetectionAugmentation
from src.tasks.ball_detection.data.datasets.reader import open_dataset
from src.tasks.ball_detection.data.sequences import SequenceDataset
from src.tasks.ball_detection.data.windows.all_frames import AllFrameWindowConfig
from src.tasks.ball_detection.data.windows.dataset import FrozenBallWindowDataset
from src.tasks.ball_detection.data.windows.plan import prepare_windows
from src.tasks.ball_detection.visualization.preview.video import window_batch
from src.utils.data.heatmaps import heatmaps_to_argmax, refine_peaks_log_parabolic
from src.utils.geometry.keypoints import denormalize_grid_keypoints
from tests.support.tasks.ball_detection.training_data import (
    inputs,
    tracknet,
    training_config,
)
from tests.support.tasks.ball_detection.web import ball, frame, write_web_clip


@pytest.mark.parametrize("flip", [False, True])
def test_resized_heatmaps_keep_edge_positives_and_original_references(
    tmp_path: Path, flip: bool
) -> None:
    # The last point lies between grid centres and must stay fractional.
    points = [(63.0, 18.0), (20.0, 47.5), (63.5, 47.0), (25.0, 12.0)]
    write_web_clip(
        tmp_path / "ball_detection/web",
        "chat_annotation/match__edge",
        [frame(i, ball(xy=xy)) for i, xy in enumerate(points)],
    )
    config = training_config(tmp_path, frames=4, names=("web",))
    config.data.image_size = [16, 32]
    config.data.heatmap_size = [16, 32]
    config.data.augmentation.horizontal_flip.enabled = flip
    config.data.augmentation.horizontal_flip.prob = 1.0
    dataset = SequenceDataset(
        inputs(tmp_path, "web"),
        "train",
        stride=1,
        config=config,
        augmentation=BallDetectionAugmentation(config.data.augmentation)
        if flip
        else None,
    )
    sample = dataset[0]
    assert sample["supervised"].all() and sample["visibility"][:, 0].all()
    assert sample["candidate_reference"]["observed"].all()
    np.testing.assert_array_equal(sample["candidate_reference"]["xy"], points)
    if not flip:
        np.testing.assert_array_equal(sample["coords"][:, 0], points)
    # Points in the strip after the last centre are supervised at that centre.
    centers = np.minimum(points, [63.0, 47.0])
    if flip:
        centers[:, 0] = 63.0 - centers[:, 0]
    np.testing.assert_allclose(
        _decoded_px(sample["heatmaps"], 64, 48), centers, atol=1e-3
    )
    assert int(sample["heatmaps"][0].argmax()) % 32 == (0 if flip else 31)


def test_ball_after_the_last_centre_stays_inside_an_enlarged_image(
    tmp_path: Path,
) -> None:
    # x = 63.875 and y = 47.875 of a 64x48 image map past the edge of the 128x96 input.
    points = [(63.875, 20.0), (10.0, 47.875)]
    write_web_clip(
        tmp_path / "ball_detection/web",
        "chat_annotation/match__small",
        [frame(i, ball(xy=xy)) for i, xy in enumerate(points)],
    )
    config = training_config(tmp_path, frames=2, names=("web",))
    config.data.image_size = [96, 128]
    config.data.heatmap_size = [48, 64]
    sample = SequenceDataset(
        inputs(tmp_path, "web"), "train", stride=1, config=config
    )[0]
    assert sample["visibility"][:, 0].tolist() == [1.0, 1.0]
    np.testing.assert_allclose(
        _decoded_px(sample["heatmaps"], 64, 48), [(63.0, 20.0), (10.0, 47.0)], atol=0.02
    )


def _decoded_px(heatmaps: torch.Tensor, width: int, height: int) -> np.ndarray:
    """Image pixels, by the decode that the scene and the evaluation apply to a model output."""
    coords, _ = heatmaps_to_argmax(heatmaps)
    refined = refine_peaks_log_parabolic(heatmaps, coords)
    return denormalize_grid_keypoints(refined.numpy(), width, height)


@pytest.mark.parametrize("flip", [False, True])
def test_training_target_decodes_to_its_label_at_the_deployed_sizes(
    tmp_path: Path, flip: bool
) -> None:
    # A width-ratio target came back up to 1.5 px to the lower right of its label,
    # and a flipped one to the upper left.
    points = [(40.0, 30.25), (640.0, 360.0), (1240.5, 690.0), (900.0, 100.0)]
    write_web_clip(
        tmp_path / "ball_detection/web",
        "chat_annotation/match__wide",
        [frame(i, ball(xy=xy)) for i, xy in enumerate(points)],
        size=(1280, 720),
        native_size=(1280, 720),
    )
    config = training_config(tmp_path, frames=4, names=("web",))
    config.data.image_size = [288, 512]
    config.data.heatmap_size = [72, 128]
    config.data.augmentation.horizontal_flip.enabled = True
    config.data.augmentation.horizontal_flip.prob = float(flip)
    sample = SequenceDataset(
        inputs(tmp_path, "web"),
        "train",
        stride=1,
        config=config,
        augmentation=BallDetectionAugmentation(config.data.augmentation),
    )[0]
    expected = np.array([(1279.0 - x if flip else x, y) for x, y in points])
    np.testing.assert_allclose(
        _decoded_px(sample["heatmaps"], 1280, 720), expected, atol=0.02
    )
    np.testing.assert_allclose(sample["coords"][:, 0], expected, atol=1e-3)


@pytest.mark.parametrize("scale", [1, 2])
def test_temporal_window_retains_native_last_pixel_and_fractional_edge(
    tmp_path: Path, scale: int
) -> None:
    # The last native centre maps to 63.5 in a half-size recording.
    width, height = 64 * scale, 48 * scale
    native = [
        (width - 1.0, 12.0),
        (20.0, height - 0.5),
        (width - 0.5, height - 1.0),
        (0.0, 0.0),
    ]
    rows = [
        frame(
            i, ball(xy=(x / scale, y / scale)).model_copy(update={"xy_native": (x, y)})
        )
        for i, (x, y) in enumerate(native)
    ]
    write_web_clip(
        tmp_path / "ball_detection/web",
        "chat_annotation/match__edge",
        rows,
        native_size=(width, height),
    )
    plan = tmp_path / "windows"
    prepare_windows(
        inputs(tmp_path, "web"),
        plan,
        configs=[
            AllFrameWindowConfig(4, max_window_length=4, pack_length=4, pack_stride=4)
        ],
    )
    sample = FrozenBallWindowDataset(plan / "train_T4.json", split="train")[0]
    assert sample["position_valid"].all() and sample["heatmap_valid"].all()
    assert sample["position_weight"].sum() == sample["heatmap_weight"].sum() == 4
    torch.testing.assert_close(
        sample["uv"],
        torch.tensor(
            [[1.0, 12 / (height - 1)], [20 / (width - 1), 1.0], [1.0, 1.0], [0.0, 0.0]]
        ),
    )


def test_inexact_resize_ratio_keeps_the_last_in_image_subpixel(tmp_path: Path) -> None:
    # At 1024/3920 scale, this stored x is one float32 step below 1024.
    # Its normalized u rounds one step above float32(3920/3919).
    edge = ball(xy=(1023.9999389648438, 192.0)).model_copy(
        update={"xy_native": (3919.9998, 735.0)}
    )
    write_web_clip(
        tmp_path / "ball_detection/web",
        "chat_annotation/match__edge",
        [frame(0, edge), frame(1)],
        size=(1024, 768),
        native_size=(3920, 2940),
    )
    data = inputs(tmp_path, "web")
    config = training_config(tmp_path, names=("web",))
    config.data.image_size = [288, 512]
    config.data.heatmap_size = [288, 512]
    conv = SequenceDataset(data, "train", stride=1, config=config)[0]
    assert conv["visibility"][0, 0] == 1 and conv["supervised"][0]
    np.testing.assert_allclose(
        _decoded_px(conv["heatmaps"][:1], 1024, 768), [(1023.0, 192.0)], atol=1e-2
    )

    plan = tmp_path / "windows"
    prepare_windows(
        data,
        plan,
        configs=[
            AllFrameWindowConfig(2, max_window_length=2, pack_length=2, pack_stride=2)
        ],
    )
    sample = FrozenBallWindowDataset(plan / "train_T2.json", split="train")[0]
    assert sample["position_valid"][0] and sample["heatmap_valid"][0]
    assert sample["position_weight"][0] == sample["heatmap_weight"][0] == 1
    assert sample["uv"][0, 0] == 1
    assert sample["uv"][0, 1].item() == pytest.approx(735 / 2939)


def test_tracknet_corner_survives_downsampling(tmp_path: Path) -> None:
    tracknet(tmp_path, ["train"], ["observed", "observed"], xy=(63, 47))
    config = training_config(tmp_path)
    config.data.image_size = [24, 32]
    data = inputs(tmp_path, "tracknet")
    sample = SequenceDataset(data, "train", stride=1, config=config)[0]
    assert sample["supervised"].all() and sample["visibility"][:, 0].all()
    assert (sample["heatmaps"][:, -1, -1] == 1.0).all()
    assert sample["coords"][0, 0].tolist() == [63.0, 47.0]

    # Evaluation retains only normalization, even for a training recipe that
    # always flips. The corner must remain at the bottom right.
    config.data.augmentation.normalize_imagenet.enabled = True
    config.data.augmentation.horizontal_flip.enabled = True
    config.data.augmentation.horizontal_flip.prob = 1.0
    normalize = BallDetectionAugmentation.from_eval_config(config.data.augmentation)
    normalized = SequenceDataset(
        data, "train", stride=1, config=config, augmentation=normalize
    )[0]
    assert not torch.equal(normalized["images"], sample["images"])
    torch.testing.assert_close(normalized["heatmaps"], sample["heatmaps"])
    torch.testing.assert_close(normalized["coords"], sample["coords"])


def test_augmentation_preview_draws_the_window_targets(tmp_path: Path) -> None:
    # The preview once drew u = 63.5 / 63 here, outside the image it shows.
    root = tmp_path / "ball_detection/web"
    rows = [frame(0, ball(xy=(63.5, 12.0)))] + [frame(i) for i in range(1, 32)]
    write_web_clip(root, "chat_annotation/match__edge", rows)
    batch = window_batch(open_dataset(root), "chat_annotation/match__edge", 0)
    assert batch["position_valid"][0, 0] and not batch["position_valid"][0, 1:].any()
    torch.testing.assert_close(batch["uv"][0, 0], torch.tensor([1.0, 12 / 47]))
