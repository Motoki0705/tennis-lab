from pathlib import Path

import pytest

from src.tennis_scene.clip_studio.project import ClipSource
from src.tennis_scene.generate_dataset.manifest import load_dataset_manifest
from src.tennis_scene.unsegmented.media import chunk_windows, export_windows
from src.tennis_scene.unsegmented.windows import Window
from src.utils.io import load_json
from src.utils.video import VideoInfo


def test_chunk_tail_uses_the_requested_end() -> None:
    assert chunk_windows(1, 6.25, 2.5) == [
        Window(1, 3.5),
        Window(3.5, 6),
        Window(6, 6.25),
    ]


def test_repeated_worker_commits_each_clip_and_resumes_missing_registration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tennis_scene.clip_studio import export
    from src.tennis_scene.unsegmented import media

    def encode(_camera: object, _plan: object, path: Path, *_args: object) -> None:
        path.write_bytes(b"encoded")

    monkeypatch.setattr(export, "_write_camera_video", encode)
    monkeypatch.setattr(export, "_verify_exported_video", lambda *_: None)
    monkeypatch.setattr(media, "probe_video_info", lambda _: VideoInfo(10, 64, 36, 120))
    root = tmp_path / "chunks"
    sources = [
        ClipSource(tmp_path / "cam0.mp4", "cam0", 0.0),
        ClipSource(tmp_path / "cam1.mp4", "cam1", 1.0),
    ]
    ranges = chunk_windows(2, 5, 1.5)

    def export_ranges(selected: list[Window]) -> None:
        export_windows(
            sources,
            selected,
            dataset_id="test_dataset",
            video_id="video_005",
            prefix="chunk",
            output=root,
            fps=10.0,
            crf=17,
            workers=1,
        )

    export_ranges(ranges)
    ids = ["video_005/chunk_0002000", "video_005/chunk_0003500"]
    dataset = load_dataset_manifest(root)
    assert sorted(dataset.clips) == ids
    last = root / dataset.clips[ids[-1]].path / "clip.json"
    assert [c["source_frame_start"] for c in load_json(last)["cameras"]] == [35, 45]

    # The media was installed and is intact, but the parent never registered it.
    dataset.clips.pop(ids[-1])
    dataset.save(root)
    monkeypatch.setattr(
        export,
        "_write_camera_video",
        lambda *_: pytest.fail("complete media must be reused"),
    )
    export_ranges(ranges)
    assert sorted(load_dataset_manifest(root).clips) == ids
    with pytest.raises(ValueError, match="outside the requested inventory"):
        export_ranges(ranges[:1])
