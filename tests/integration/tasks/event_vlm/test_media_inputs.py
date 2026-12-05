from dataclasses import replace
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
from av.video.frame import PictureType
from numpy.typing import NDArray
from PIL import Image

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.base.annotation.media import Timeline, encode_video, probe_video
from src.tasks.event_vlm.inputs import (
    InputSettings,
    derive_input,
    iter_model_frames,
    presentation_span,
    render_frame_sheets,
)
from src.tasks.event_vlm.media import (
    inspect_view,
    materialize_presentation_frames,
    materialize_view,
)
from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    FrameClock,
    GroundTruth,
    PresentationClock,
    Split,
    TargetView,
    Window,
    WindowView,
    require_training_split,
)
from src.tasks.event_vlm.sft.adapters import video_payloads
from src.tasks.event_vlm.sft.chat import make_example, prepare_chat
from src.tasks.event_vlm.sources import SourceView, from_web_annotation
from src.utils.io import write_json_atomic

SIZE = (80, 48)
FPS = (60_000, 1_001)
FRAMES = 16


def test_overlapping_vfr_windows_remux_once_and_keep_native_model_timestamps(
    tmp_path: Path,
) -> None:
    clock = PresentationClock(
        time_base=(1, 1000),
        frame_pts=(0, 51, 100, 180, 203, 300, 331, 425, 490),
        last_duration=45,
    )
    view = SourceView(
        "cam0", Asset(path="released-input.mp4", sha256="a" * 64), clock, SIZE
    )
    source_frames = []

    def read(index: int) -> av.VideoFrame:
        source_frames.append(index)
        pixels: NDArray[np.uint8] = np.full(
            (SIZE[1], SIZE[0], 3), 25 + index * 12, dtype=np.uint8
        )
        return av.VideoFrame.from_ndarray(pixels, format="rgb24")

    spans = [(2, 7), (4, 9), (2, 7)]
    media = materialize_presentation_frames(
        tmp_path, "web/clip", view, (20, 1), spans, read
    )
    assert source_frames == list(range(2, 9))
    assert len(media) == 2

    def decode_window(
        root: Path, window: WindowView
    ) -> tuple[Timeline, NDArray[np.uint8]]:
        path = root / window.video.path
        assert sha256_file(path) == window.video.sha256
        timeline = probe_video(path)
        with av.open(str(path)) as reader:
            frames = list(reader.decode(video=0))
        assert len(frames) == len(timeline.pts) and frames[0].key_frame
        return timeline, np.stack([np.asarray(frame.to_image()) for frame in frames])

    decoded = {}
    for (start, stop), window_view in media.items():
        timeline, pixels = decode_window(tmp_path, window_view)
        assert len(timeline.pts) == stop - start and timeline.pts[0] == 0
        if start == 2:
            assert [
                duration * timeline.time_base for duration in timeline.durations
            ] == [Fraction(n, 1000) for n in (80, 23, 97, 31, 94)]
        for index, frame in enumerate(pixels, start=start):
            assert frame.mean() == pytest.approx(25 + index * 12, abs=3)
        decoded[start, stop] = timeline, pixels

    rebuild = tmp_path / "rebuild"
    rebuild.mkdir()
    source_frames.clear()
    rebuilt = materialize_presentation_frames(
        rebuild, "web/clip", view, (20, 1), spans, read
    )
    assert source_frames == list(range(2, 9))
    assert rebuilt.keys() == media.keys()
    for span, window_view in rebuilt.items():
        # The muxer's bitrate box can vary independently of the decoded video.
        exclude = {"video": {"sha256"}}
        assert window_view.model_dump(exclude=exclude) == media[span].model_dump(
            exclude=exclude
        )
        timeline, pixels = decode_window(rebuild, window_view)
        first_timeline, first_pixels = decoded[span]
        assert timeline == first_timeline
        np.testing.assert_array_equal(pixels, first_pixels)
    candidate = Candidate(
        candidate_id="web/clip/web_annotation/e001",
        clip_id="web/clip",
        split="train",
        source="web_annotation",
        original_frame=4,
        original_fps=(20, 1),
        camera_views=(TargetView(camera_id="cam0", pts=203, time_base=(1, 1000)),),
        ground_truth=GroundTruth(
            event_id="e001",
            original_frame=4,
            kind="net",
            subtype="net_fault",
            annotation_status="certain",
        ),
    )
    window = Window(
        candidate_id=candidate.candidate_id,
        clip_id=candidate.clip_id,
        split="train",
        original_fps=(20, 1),
        clip_frames=9,
        source_start=2,
        source_stop=7,
        target_frame=4,
        camera_views=(media[2, 7],),
    )
    chat = prepare_chat(
        make_example(candidate, window),
        "a1",
        for_training=True,
        settings=InputSettings(
            before_s=0.15, after_s=0.15, sample_fps=(10, 1), camera_ids=("cam0",)
        ),
    )
    assert "0.103000 s from the first displayed frame (sample 2 of 3)" in chat.question
    (video,) = video_payloads(chat, tmp_path)
    assert [i / video.fps for i in video.indices] == [0.0, 0.103, 0.2]


def _write_source(path: Path, phase: int, first: int) -> None:
    # An asymmetric pattern gives every frame and each camera a separate identity.
    with av.open(str(path), "w", options={"video_track_timescale": "60000"}) as writer:
        stream = writer.add_stream("libx264", rate=Fraction(*FPS))
        stream.options = {"crf": "12", "x264-params": "bframes=2:b-adapt=0:keyint=60"}
        stream.width, stream.height = SIZE
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1_001, 60_000)
        stream.time_base = Fraction(1, 60_000)
        for index in range(FRAMES):
            plane: NDArray[np.uint8] = np.empty((SIZE[1], SIZE[0], 3), dtype=np.uint8)
            plane[:] = 18 + 9 * index + phase
            plane[:, :20, :] = 170 + phase
            frame = av.VideoFrame.from_ndarray(plane, format="rgb24")
            frame.pts = index + first
            frame.time_base = Fraction(1_001, 60_000)
            writer.mux(stream.encode(frame))
        writer.mux(stream.encode())


def test_native_cuts_keep_frame_identity_and_teacher_sheet_reuses_model_pixels(
    tmp_path: Path,
) -> None:
    spans = ((2, 14), (6, 16))
    media = []
    original = []
    for camera, phase, first_frame in [("a", 0, 7), ("b", 15, 11)]:
        source = tmp_path / f"{camera}.mp4"
        _write_source(source, phase, first_frame)
        view = inspect_view(
            tmp_path,
            camera,
            Asset(path=source.name, sha256=sha256_file(source)),
            FPS,
            SIZE,
            FRAMES,
        )
        with av.open(str(source)) as reader:
            video = reader.streams.video[0]
            visible = list(reader.decode(video))
            assert PictureType.B in {frame.pict_type for frame in visible}
            assert view.clock.first_pts == visible[0].pts and view.clock.first_pts > 0
            original.append([np.asarray(frame.to_image()) for frame in visible])
        media.append(
            materialize_view(tmp_path, tmp_path, "set/rally", view, FPS, FRAMES, spans)
        )

    def window(start: int, stop: int) -> Window:
        return Window(
            candidate_id=f"source/{start}",
            clip_id="set/rally",
            split="train",
            original_fps=FPS,
            clip_frames=FRAMES,
            source_start=start,
            source_stop=stop,
            target_frame=8,
            camera_views=tuple(view[start, stop] for view in media),
        )

    for start, stop in spans:
        view = media[0][start, stop]
        with av.open(str(tmp_path / view.video.path)) as reader:
            copied = list(reader.decode(video=0))
        assert [frame.pts for frame in copied] == list(
            range(0, (stop - start) * 1_001, 1_001)
        )
        np.testing.assert_allclose(
            [int(np.asarray(frame.to_image())[21, 35, 0]) for frame in copied],
            [
                int(original[0][source_frame][21, 35, 0])
                for source_frame in range(start, stop)
            ],
            atol=2,
            rtol=0,
        )

    selected = window(6, 16)
    settings = InputSettings(
        before_s=0.035,
        after_s=0.06,
        sample_fps=(30, 1),
        camera_ids=("b", "a"),
        size=(40, 24),
    )
    plan = derive_input(selected, settings)
    assert plan.source_frames == (6, 8, 10)
    frames = list(iter_model_frames(plan, tmp_path))
    assert [frame.relative_time_s for frame in frames] == [
        Fraction(-1_001, 30_000),
        Fraction(0),
        Fraction(1_001, 30_000),
    ]
    assert (
        frames[1].images[0].getpixel((25, 12))[0]
        > frames[1].images[1].getpixel((25, 12))[0] + 10
    )

    first_sheets = tmp_path / "first"
    second_sheets = tmp_path / "second"
    first = render_frame_sheets(plan, tmp_path, first_sheets)
    second = render_frame_sheets(
        derive_input(selected, settings), tmp_path, second_sheets
    )
    assert first == second
    assert (first_sheets / "manifest.json").read_bytes() == (
        second_sheets / "manifest.json"
    ).read_bytes()
    with Image.open(first_sheets / first[0].path) as page:
        # Second row is the target frame. The caption band marks it and the panel is unchanged.
        assert page.getpixel((0, 47)) == (104, 39, 0)
        assert np.array_equal(
            np.asarray(page.crop((0, 68, 40, 92))), np.asarray(frames[1].images[0])
        )


def _published_labels(
    root: Path, document: dict[str, Any], partition_split: Split, mismatch: str = ""
) -> str:
    version = "web-events-v1"
    label_schema = "web_event_labels.v1"
    partitions = {}
    for split, subdir, use in (
        ("train", "sft/train", "sft_training"),
        ("val", "sft/val", "sft_validation"),
        ("test", "evaluation/test", "evaluation_only"),
    ):
        directory = root / subdir
        labels_path = directory / "clips/rally/labels.json"
        clips = []
        if split == partition_split:
            write_json_atomic(labels_path, document)
            clips.append(
                {
                    "clip_id": "rally",
                    "youtube_id": "video",
                    "channel": "channel",
                    "split": "test" if mismatch == "row" else split,
                    "labels": {
                        "path": "clips/rally/labels.json",
                        "sha256": sha256_file(labels_path),
                    },
                }
            )
        path = directory / "manifest.json"
        write_json_atomic(
            path,
            {
                "schema": "web_event_split.v1",
                "version": version,
                "partial": True,
                "split": split,
                "use": "evaluation_only"
                if mismatch == "use" and split == partition_split
                else use,
                "labels_schema": label_schema,
                "clips": clips,
            },
        )
        partitions[split] = {
            "path": path.relative_to(root).as_posix(),
            "sha256": sha256_file(path),
            "use": use,
        }
    manifest = root / "manifest.json"
    write_json_atomic(
        manifest,
        {
            "schema": "web_event_dataset_partial.v1",
            "version": version,
            "partial": True,
            "labels_schema": label_schema,
            "splits": partitions,
        },
    )
    manifest_digest: str = sha256_file(manifest)
    return manifest_digest


def _label(frame: int, pts: int, frames: int, split: Split) -> dict[str, Any]:
    return {
        "schema": "web_event_labels.v1",
        "clip_id": "rally",
        "youtube_id": "video",
        "split": split,
        "fps": FPS[0] / FPS[1],
        "frames": frames,
        "time_base": "1/90000",
        "events": [
            {
                "id": "e1",
                "frame": frame,
                "clip_pts": pts,
                "time_seconds": float(Fraction(pts, 90_000)),
                "kind": "net",
                "subtype": "net_fault",
                "status": "probable",
                "cameras": ["cam0"],
            }
        ],
        "excluded_events": [],
        "unlabelable": [],
    }


def test_web_pts_survives_candidate_window_cut_and_model_input(tmp_path: Path) -> None:
    base = Fraction(1, 90_000)
    target = 213
    pts = tuple(frame * 1500 + (320 if frame >= target else 0) for frame in range(218))
    declared = PresentationClock(
        time_base=(1, 90_000), frame_pts=pts, last_duration=1500
    )
    source = tmp_path / "web.mp4"
    encode_video(
        source,
        width=SIZE[0],
        height=SIZE[1],
        time_base=base,
        rate=Fraction(*FPS),
        frames=(
            (
                av.VideoFrame.from_ndarray(
                    np.full((SIZE[1], SIZE[0], 3), 80, np.uint8), format="rgb24"
                ),
                tick,
                declared.duration(index),
            )
            for index, tick in enumerate(pts)
        ),
        crf=14,
        preset="veryfast",
    )
    asset = Asset(path=source.name, sha256=sha256_file(source))
    view = inspect_view(
        tmp_path, "cam0", asset, FPS, SIZE, len(pts), presentation_clock=declared
    )
    digest = _published_labels(
        tmp_path, _label(target, 319_820, len(pts), "train"), "train"
    )
    load_candidates = partial(
        from_web_annotation,
        tmp_path,
        manifest_sha256=digest,
        clip_id="rally",
        split="train",
        fps=FPS,
        frames=len(pts),
    )
    (candidate,) = load_candidates(camera_views=(view,))
    assert candidate.source == "web_annotation"
    assert candidate.original_frame == target
    assert (
        candidate.ground_truth is not None
        and candidate.ground_truth.subtype == "net_fault"
    )
    anchor = candidate.camera_views[0]
    assert anchor.pts * Fraction(*anchor.time_base) == Fraction(15_991, 4_500)

    cfr = replace(
        view, clock=FrameClock(time_base=(1, 60_000), first_pts=0, pts_step=1001)
    )
    with pytest.raises(ValueError, match="declared presentation clock"):
        load_candidates(camera_views=(cfr,))
    wrong = declared.model_copy(
        update={"frame_pts": tuple(range(0, 1500 * len(pts), 1500))}
    )
    with pytest.raises(ValueError, match="label PTS disagrees"):
        load_candidates(camera_views=(replace(view, clock=wrong),))
    with pytest.raises(ValueError, match="declared presentation clock"):
        inspect_view(
            tmp_path, "cam0", asset, FPS, SIZE, len(pts), presentation_clock=wrong
        )

    span = presentation_span(declared, target, 0.036, 0.019)
    assert span == (212, 215)
    (start, stop) = span
    saved = materialize_view(tmp_path, tmp_path, "rally", view, FPS, len(pts), [span])[
        span
    ]
    window = Window(
        clip_id=candidate.clip_id,
        candidate_id=candidate.candidate_id,
        split="train",
        original_fps=FPS,
        clip_frames=len(pts),
        source_start=start,
        source_stop=stop,
        target_frame=target,
        camera_views=(saved,),
    )
    restored = Window.model_validate_json(window.model_dump_json())
    restored.require_candidate(candidate)
    timeline = probe_video(tmp_path / saved.video.path)
    assert [tick * timeline.time_base for tick in timeline.pts] == [
        0,
        Fraction(91, 4500),
        Fraction(83, 2250),
    ]
    assert [ticks * timeline.time_base for ticks in timeline.durations] == [
        Fraction(91, 4500),
        Fraction(1, 60),
        Fraction(1, 60),
    ]
    assert declared.pts(start) * base + timeline.boundary(target - start) == Fraction(
        15_991, 4_500
    )
    settings = InputSettings(
        before_s=0.036, after_s=0.019, sample_fps=(59, 1), camera_ids=("cam0",)
    )
    plan = derive_input(restored, settings)
    assert plan.source_frames == (212, 213, 214)
    assert [frame.relative_time_s for frame in iter_model_frames(plan, tmp_path)] == [
        Fraction(-91, 4500),
        0,
        Fraction(1, 60),
    ]


@pytest.mark.parametrize("mismatch", ["absent", "use", "row", "label"])
def test_web_evaluation_labels_are_rejected_as_training(
    tmp_path: Path, mismatch: str
) -> None:
    declared = PresentationClock(
        time_base=(1, 90_000), frame_pts=(0, 1_500, 3_010), last_duration=1_500
    )
    view = SourceView("cam0", Asset(path="web.mp4", sha256="a" * 64), declared, SIZE)
    digest = _published_labels(
        tmp_path,
        _label(1, 1_500, 3, "test"),
        "test" if mismatch == "absent" else "train",
        mismatch,
    )
    with pytest.raises(
        ValueError,
        match="train split|disagrees with train|disagrees with the train row",
    ):
        from_web_annotation(
            tmp_path,
            manifest_sha256=digest,
            clip_id="rally",
            split="train",
            fps=FPS,
            frames=3,
            camera_views=(view,),
        )
    if mismatch == "absent":
        (candidate,) = from_web_annotation(
            tmp_path,
            manifest_sha256=digest,
            clip_id="rally",
            split="test",
            fps=FPS,
            frames=3,
            camera_views=(view,),
        )
        assert candidate.split == "test"
        with pytest.raises(ValueError, match="Training input requires the train split"):
            require_training_split(candidate.split)
