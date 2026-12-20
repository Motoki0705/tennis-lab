from pathlib import Path

import pytest

from src.utils.paths import PROJECT_ROOT
from tests.support.tasks.ball_detection.web import ball, frame, write_web_clip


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
