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
