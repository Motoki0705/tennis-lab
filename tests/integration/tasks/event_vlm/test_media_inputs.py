from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from av.video.frame import PictureType
from numpy.typing import NDArray
from PIL import Image

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.inputs import (
    InputSettings,
    derive_input,
    iter_model_frames,
    render_frame_sheets,
)
from src.tasks.event_vlm.media import inspect_view, materialize_view
from src.tasks.event_vlm.schema import Asset, Window

SIZE = (80, 48)
FPS = (60_000, 1_001)
FRAMES = 16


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
