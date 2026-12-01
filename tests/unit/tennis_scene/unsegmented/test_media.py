from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest

from src.tennis_scene.clip_studio.project import ClipSource
from src.tennis_scene.generate_dataset.manifest import load_dataset_manifest
from src.tennis_scene.unsegmented.media import (
    MEDIA_BINDING,
    WINDOW_REPORT_SCHEMA,
    chunk_frame_spans,
    chunk_windows,
    export_windows,
)
from src.tennis_scene.unsegmented.windows import Window
from src.utils.io import load_json
from src.utils.video import VideoInfo


def test_chunk_tail_uses_the_requested_end() -> None:
    assert chunk_windows(1, 6.25, 2.5) == [
        Window(1, 3.5),
        Window(3.5, 6),
        Window(6, 6.25),
    ]


@pytest.fixture
def stub_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.tennis_scene.clip_studio import export

    def encode(
        camera: export.CameraExportPlan, _plan: object, path: Path, *_args: object
    ) -> None:
        path.write_text(",".join(map(str, camera.frame_indices)))

    monkeypatch.setattr(export, "_write_camera_video", encode)
    monkeypatch.setattr(export, "_verify_exported_video", lambda *_: None)


def _sources(tmp_path: Path, offset: float) -> list[ClipSource]:
    sources = [
        ClipSource(tmp_path / "cam0.mp4", "cam0", 0.0),
        ClipSource(tmp_path / "cam1.mp4", "cam1", offset),
    ]
    for source in sources:
        source.path.write_bytes(b"source")
    return sources


@pytest.mark.usefixtures("stub_encoding")
def test_repeated_worker_commits_each_clip_and_resumes_missing_registration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tennis_scene.clip_studio import export
    from src.tennis_scene.unsegmented import media

    monkeypatch.setattr(media, "probe_video_info", lambda _: VideoInfo(10, 64, 36, 120))
    root = tmp_path / "chunks"
    sources = _sources(tmp_path, 1.0)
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


@pytest.mark.usefixtures("stub_encoding")
def test_fractional_chunks_use_one_output_and_source_frame_grid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tennis_scene.unsegmented import media

    fps = 60000 / 1001
    monkeypatch.setattr(
        media, "probe_video_info", lambda _: VideoInfo(fps, 64, 36, 30_000)
    )
    root = tmp_path / "chunks"
    sources = _sources(tmp_path, 26.0)
    export_windows(
        sources,
        chunk_windows(150, 450, 60),
        dataset_id="test_dataset",
        video_id="video_005",
        prefix="chunk",
        output=root,
        fps=fps,
        crf=17,
        workers=1,
    )
    paths = [
        root / row.path for _, row in sorted(load_dataset_manifest(root).clips.items())
    ]
    manifests = [load_json(path / "clip.json") for path in paths]
    binding = load_json(root / MEDIA_BINDING)
    spans = chunk_frame_spans(manifests, binding)
    assert [end - first for first, end in spans.values()] == [
        3596,
        3597,
        3596,
        3597,
        3596,
    ]
    indices = [
        int(i)
        for path in paths
        for i in (path / "media/cam1.mp4").read_text().split(",")
    ]
    first = round((150 + 26) * fps)
    assert indices == list(range(first, first + round(300 * fps)))

    cam = manifests[1]["cameras"][1]
    for offset in (-1, 1):
        cam["source_frame_start"] = indices[3596] + offset
        with pytest.raises(
            ValueError, match="source frames disagree with the shared grid"
        ):
            chunk_frame_spans(manifests, binding)

    for offset in (-1, 1):
        shifted = load_json(paths[1] / "clip.json")
        for key in ("global_start_sec", "global_end_sec"):
            shifted[key] += offset / fps
        for camera in shifted["cameras"]:
            camera["source_frame_start"] += offset
            camera["source_frame_end"] += offset
        with pytest.raises(ValueError, match="gap or overlap between chunk frame spans"):
            chunk_frame_spans([manifests[0], shifted, *manifests[2:]], binding)


@pytest.mark.usefixtures("stub_encoding")
@pytest.mark.parametrize("altered", ["media", "synchronization", "encoding"])
def test_window_report_and_reuse_reject_different_media_bindings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    altered: str,
) -> None:
    from src.tennis_scene.unsegmented import media

    monkeypatch.setattr(media, "probe_video_info", lambda _: VideoInfo(30, 64, 36, 150))
    sources = _sources(tmp_path, 0.5)
    chunks = tmp_path / "chunks"
    export = partial(
        export_windows,
        dataset_id="test_dataset",
        video_id="video_005",
        fps=30.0,
        workers=1,
    )
    export(sources, [Window(1, 2)], prefix="chunk", output=chunks, crf=17)
    report = {**load_json(chunks / MEDIA_BINDING), "schema": WINDOW_REPORT_SCHEMA}
    windows = tmp_path / "windows"
    export(
        sources,
        [Window(1, 2)],
        prefix="window",
        output=windows,
        crf=17,
        window_report=report,
    )
    crf = 18 if altered == "encoding" else 17
    if altered == "media":
        sources[0].path.write_bytes(b"edited")
    if altered == "synchronization":
        sources[0] = replace(sources[0], offset_sec=0.1)
    with pytest.raises(ValueError, match="Window report pins different"):
        export(
            sources,
            [Window(1, 2)],
            prefix="window",
            output=windows,
            crf=crf,
            window_report=report,
        )
    with pytest.raises(ValueError, match="Existing media pins different"):
        export(sources, [Window(1, 2)], prefix="chunk", output=chunks, crf=crf)
