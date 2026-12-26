"""A copy shows the chosen frames as the camera stored them, or there is no copy."""

from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from av.video.reformatter import ColorPrimaries, ColorRange, Colorspace, ColorTrc

from src.utils.video.reader import VideoReadError
from src.utils.video.resample import Resampling
from src.utils.video.transcode import X264, Nvenc, PictureNotPlain, copy_frames

RATE = Fraction(30000, 1001)
FRAMES = 60
WIDTH, HEIGHT = 160, 96  # the GPU encodes nothing smaller than 145x49
ENCODERS = [X264(10, threads=2), pytest.param(Nvenc(10), marks=pytest.mark.cuda)]


def brightness(index: int) -> int:
    """From 0 to 236, so that a wrong range of values is noticed as well."""
    return 4 * index


def record(
    path: Path,
    indices: Iterable[int] = range(FRAMES),
    *,
    pixels: str = "yuvj420p",
    first: int = 0,
    rotation: int = 0,
    aspect: Fraction = Fraction(1),
) -> Path:
    """Write the full range of values with its tags, as a camera does.

    Only frames 0, 24 and 48 are key frames, and 21 to 23 are stored after frame 24.
    """
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=RATE)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, pixels
        layout = "keyint=24:min-keyint=24:scenecut=0:open-gop=1:bframes=3:b-adapt=0"
        stream.options = {"crf": "5", "x264-params": layout}
        context = stream.codec_context
        context.sample_aspect_ratio = aspect
        context.color_range = ColorRange.JPEG
        context.colorspace = Colorspace.ITU709
        context.color_primaries = ColorPrimaries.BT709
        context.color_trc = ColorTrc.BT709
        if rotation:
            stream.set_display_rotation(rotation)
        for index in indices:
            gray: np.ndarray = np.full((HEIGHT, WIDTH), brightness(index), np.uint8)
            frame = av.VideoFrame.from_ndarray(gray, format="gray").reformat(
                format=pixels, src_color_range="JPEG", dst_color_range="JPEG"
            )
            frame.pts, frame.time_base = first + index, 1 / RATE
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
    return path


def shown(path: Path) -> list[int]:
    """Which frames of the recording a video shows, by their brightness as stored."""
    found = []
    with av.open(str(path)) as video:
        for frame in video.decode(video=0):
            luma = frame.to_ndarray(format=frame.format.name)[: frame.height]
            assert luma.max() - luma.min() <= 2
            found.append(round(float(luma.mean()) / 4))
            assert luma.mean() == pytest.approx(brightness(found[-1]), abs=1)
    return found


@pytest.mark.parametrize("first", [0, 7])
@pytest.mark.parametrize("encoder", ENCODERS)
def test_the_copy_shows_the_chosen_frames_unchanged(
    tmp_path: Path, encoder: X264 | Nvenc, first: int
) -> None:
    # A recording that does not begin at zero is counted from its first frame all the same.
    source = record(tmp_path / "source.mp4", first=first)
    chosen = [22, 23, 23, 24, 25, 28, 28, 28, 47, 59]
    calls = []
    copy_frames(
        source,
        chosen,
        tmp_path / "copy.mp4",
        source_fps=float(RATE),
        fps=60.0,
        encoder=encoder,
        on_frame=lambda: calls.append(len(calls)),
    )
    assert shown(tmp_path / "copy.mp4") == chosen
    assert len(calls) == len(chosen)
    with av.open(str(source)) as before, av.open(str(tmp_path / "copy.mp4")) as after:
        video, original = after.streams.video[0], before.streams.video[0]
        assert (video.width, video.height, video.average_rate) == (WIDTH, HEIGHT, 60)
        assert (video.start_time, video.frames) == (0, len(chosen))
        for tag in ("pix_fmt", "colorspace", "color_range", "color_primaries", "color_trc"):
            assert getattr(video.codec_context, tag) == getattr(original.codec_context, tag)


@pytest.mark.parametrize("encoder", ENCODERS)
def test_a_redrawn_copy_shows_the_chosen_frames_in_the_new_size(
    tmp_path: Path, encoder: X264 | Nvenc
) -> None:
    source = record(tmp_path / "source.mp4")
    size = (180, 100)
    columns, rows = np.meshgrid(*(np.arange(n) for n in size))
    # An enlarged part of the recording.
    positions = np.stack([5 + columns / 2, 7 + rows / 2], axis=-1).astype(np.float32)
    chosen = [22, 23, 23, 24, 28, 59]
    copy_frames(
        source,
        chosen,
        tmp_path / "copy.mp4",
        source_fps=float(RATE),
        fps=60.0,
        encoder=encoder,
        resampling=Resampling(positions),
    )
    assert shown(tmp_path / "copy.mp4") == chosen
    with av.open(str(source)) as before, av.open(str(tmp_path / "copy.mp4")) as after:
        video, original = after.streams.video[0], before.streams.video[0]
        assert (video.width, video.height, video.frames) == (*size, len(chosen))
        for tag in ("pix_fmt", "colorspace", "color_range", "color_primaries", "color_trc"):
            assert getattr(video.codec_context, tag) == getattr(original.codec_context, tag)


@pytest.mark.parametrize("encoder", ENCODERS)
@pytest.mark.parametrize(
    ("recorded", "missing"),
    [([*range(30), *range(31, FRAMES)], 30), (range(35), 35)],
    ids=["left out by the camera", "after the end"],
)
def test_a_frame_that_was_not_recorded_is_not_replaced_by_another(
    tmp_path: Path, encoder: X264 | Nvenc, recorded: Iterable[int], missing: int
) -> None:
    source = record(tmp_path / "source.mp4", recorded)
    with pytest.raises(VideoReadError, match=f"Frame {missing} is missing"):
        copy_frames(
            source,
            range(20, 40),
            tmp_path / "copy.mp4",
            source_fps=float(RATE),
            fps=float(RATE),
            encoder=encoder,
        )


@pytest.mark.parametrize("encoder", ENCODERS)
@pytest.mark.parametrize(
    ("recording", "reason"),
    [
        ({"pixels": "yuv422p"}, "pixels are stored as"),
        ({"pixels": "yuv420p10le"}, "pixels are stored as"),
        ({"rotation": 90}, "rotated by 90 degrees"),
    ],
    ids=["colour", "bits", "rotation"],
)
def test_pictures_that_a_copy_would_change_are_refused(
    tmp_path: Path, encoder: X264 | Nvenc, recording: dict, reason: str
) -> None:
    source = record(tmp_path / "source.mp4", range(8), **recording)
    with pytest.raises(PictureNotPlain, match=reason):
        copy_frames(
            source,
            range(4),
            tmp_path / "copy.mp4",
            source_fps=float(RATE),
            fps=float(RATE),
            encoder=encoder,
        )


@pytest.mark.parametrize("encoder", ENCODERS)
def test_pixels_of_another_shape_are_copied_and_become_square(
    tmp_path: Path, encoder: X264 | Nvenc
) -> None:
    """Positions in a clip are counted in pixels, so none may be added or left out."""
    source = record(tmp_path / "source.mp4", range(8), aspect=Fraction(4, 3))
    copy_frames(
        source,
        [2, 3],
        tmp_path / "copy.mp4",
        source_fps=float(RATE),
        fps=float(RATE),
        encoder=encoder,
    )
    assert shown(tmp_path / "copy.mp4") == [2, 3]
    with av.open(str(source)) as before, av.open(str(tmp_path / "copy.mp4")) as after:
        assert before.streams.video[0].sample_aspect_ratio == Fraction(4, 3)
        copied = after.streams.video[0]
        assert (copied.width, copied.height) == (WIDTH, HEIGHT)
        assert copied.sample_aspect_ratio in (None, 1)


@pytest.mark.parametrize("indices", [[], [-1, 0], [3, 2]])
def test_frames_come_in_the_order_of_the_recording(
    tmp_path: Path, indices: list[int]
) -> None:
    with pytest.raises(ValueError, match="never decrease"):
        copy_frames(
            tmp_path / "source.mp4",
            indices,
            tmp_path / "copy.mp4",
            source_fps=30.0,
            fps=30.0,
            encoder=X264(17),
        )
