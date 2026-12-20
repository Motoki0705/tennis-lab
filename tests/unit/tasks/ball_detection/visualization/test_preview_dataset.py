"""A preview never crosses clip boundaries or scores an unreviewed estimate."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from src.tasks.ball_detection.configuration import validate_preview
from src.tasks.ball_detection.visualization.preview.dataset import PreviewDataset
from src.utils.paths import PROJECT_ROOT
from tests.support.tasks.ball_detection.web import ball, frame, write_web_clip


@pytest.mark.parametrize("name", ["preview_heatmaps", "preview_augmentation"])
def test_preview_window_identity_and_masks(tmp_path: Path, name: str) -> None:
    directory = tmp_path / "data/ball_detection/web"
    write_web_clip(
        directory,
        "chat_annotation/x__a",
        [
            frame(0, ball(xy=(25.0, 11.0))),
            frame(1, ball("occlusion_estimated")),
            frame(2),
        ],
    )
    write_web_clip(
        directory,
        "chat_annotation/y__b",
        [
            frame(0, annotated=False),
            frame(1, ball(), ball("out_of_frame", None, track="other")),
        ],
    )
    # The last native pixel maps beyond the final stored pixel centre.
    edge = ball(xy=(63.5, 12.0)).model_copy(update={"xy_native": (127.0, 24.0)})
    write_web_clip(
        directory,
        "chat_annotation/z__edge",
        [frame(0, edge), frame(1)],
        native_size=(128, 96),
    )
    with initialize_config_dir(
        config_dir=str(PROJECT_ROOT / "src/tasks/ball_detection/configs"),
        version_base="1.3",
    ):
        config = compose(
            name,
            overrides=[
                f"paths.project_root={tmp_path}",
                "model.num_frames=2",
                "data.image_size=[32,64]",
                "data.heatmap_size=[32,64]",
            ],
        )
    validate_preview(config)
    preview = PreviewDataset(config)
    assert len(preview) == 4
    edge_sample = preview[3]
    assert edge_sample["supervised"].tolist() == [True, True]
    assert edge_sample["candidate_reference"]["observed"].tolist() == [True, False]
    assert edge_sample["candidate_reference"]["xy"][0].tolist() == [63.5, 12.0]
    assert edge_sample["coords"][0, 0].tolist() == [63.5, 12.0]
    assert edge_sample["heatmaps"][0, 8, 63].item() == pytest.approx(1.0)
    assert preview.window(1) == ("chat_annotation/x__a", 1)
    assert preview.window(2) == ("chat_annotation/y__b", 0)
    assert preview[0]["coords"][0, 0].tolist() == [25.0, 11.0]
    assert preview[0]["supervised"].tolist() == [True, False]
    second = preview[2]
    assert second["supervised"].tolist() == [False, True]
    # The visible ball is a positive heatmap target beside an offscreen ball,
    # but this multi-ball frame cannot supply a single-ball evaluation reference.
    assert second["visibility"][1].sum() == 1
    assert second["candidate_reference"]["observed"].tolist() == [False, False]


def test_display_checks_the_whole_shard_before_reading_a_frame(tmp_path: Path) -> None:
    from src.tasks.ball_detection.data.datasets.reader import BallDataset
    from src.tasks.ball_detection.visualization.io.store_frames import StoreSceneFrames

    key = "chat_annotation/match__camera"
    root = write_web_clip(tmp_path / "web", key, [frame(0), frame(1)])
    dataset = BallDataset(root, "web")
    path = root / dataset.metadata(key).shard
    frames = StoreSceneFrames(dataset, dataset.read_clip(key))
    assert frames.read_jpeg(0).startswith(b"\xff\xd8")
    # Corrupt only the second JPEG without changing the file length.
    payload = bytearray(path.read_bytes())
    payload[-3] ^= 1
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="shard changed"):
        frames.read_jpeg(0)
    reopened = BallDataset(root, "web")
    camera = reopened.read_clip(key)
    assert camera[0].image.read_jpeg().startswith(b"\xff\xd8")
    with pytest.raises(ValueError, match="SHA-256"):
        StoreSceneFrames(reopened, camera).read_rgb(0)


@pytest.mark.parametrize("source", ["web", "tracknet"])
def test_video_preview_binds_rgb_positions_and_timestamps_to_the_selected_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    import json
    import sys

    import torch

    from src.tasks.ball_detection.data.datasets.reader import BallDataset
    from src.tasks.ball_detection.visualization.preview import video

    root = tmp_path / "data/ball_detection" / source
    if source == "web":
        key = "chat_annotation/match__camera"
        rows = [frame(i, ball(xy=(float(i), 18.0))) for i in range(33)]
        rows[2] = frame(2, ball("occlusion_estimated"))
        write_web_clip(root, key, rows)
        expected = [1 / 63, 18 / 47]
    else:
        from src.tasks.ball_detection.generate_dataset.generation import (
            Generation,
            TrackNet,
        )
        from tests.support.tasks.ball_detection.tracknet import write_tracknet

        raw = tmp_path / "raw"
        write_tracknet(raw, ("game1",))
        folder = raw / "game1/Clip1"
        lines = [(folder / "Label.csv").read_text().splitlines()[0]]
        for j in range(33):
            name = f"{j:04d}.jpg"
            if j >= 4:
                (folder / name).write_bytes((folder / "0000.jpg").read_bytes())
            lines.append(f"{name},3,10,12,0" if j == 2 else f"{name},1,10,48,0")
        (folder / "Label.csv").write_text("\n".join(lines) + "\n")
        spec = TrackNet(
            dataset="tracknet",
            root="raw",
            fps=30,
            split={"train": ["game1"], "val": [], "test": []},
        )
        Generation(spec, raw, root).build()
        key = "tracknet/game1/Clip1"
        expected = [10 / 63, 1.0]
    output = tmp_path / "trace"
    config = (
        PROJECT_ROOT
        / "src/tasks/ball_detection/configs/augmentation/mdd_posttraining.yaml"
    )
    args = [
        "preview",
        "--dataset",
        str(root),
        "--augmentation-config",
        str(config),
        "--output",
        str(output),
        "--clip-id",
        key,
        "--start",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", args)
    previous = torch.get_num_threads()
    try:
        video.main()
        trace = json.loads((output / "trace.json").read_bytes())
        assert trace["dataset_digest"] == BallDataset(root, source).digest
        assert trace["clip_id"] == key and trace["start"] == 1
        assert trace["original_uv"][0][0] == pytest.approx(expected)
        assert trace["original_position_valid"][0][:3] == [True, False, True]
        assert trace["occlusion_eligible"] == [True]
        assert trace["timestamps"][0] == pytest.approx([i / 30 for i in range(1, 33)])
        assert (output / "augmentation.gif").is_file() and (
            output / "augmentation.png"
        ).is_file()
        args[-1] = "2"
        with pytest.raises(ValueError, match="32-frame"):
            video.main()
    finally:
        torch.set_num_threads(previous)
