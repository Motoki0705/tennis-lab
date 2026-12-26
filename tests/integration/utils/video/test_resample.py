"""New pictures show the stored one at the chosen positions, in brightness and colour."""

from collections.abc import Callable

import numpy as np
import pytest
import torch
from av.video.frame import VideoFrame
from av.video.reformatter import ColorRange, Colorspace

from src.utils.video.gpu import GpuVideoMemoryTaken, GpuVideoUnavailable
from src.utils.video.resample import CpuResampler, GpuResampler, Resampling

WIDTH, HEIGHT = 64, 48
Planes = tuple[np.ndarray, np.ndarray, np.ndarray]


def planar(planes: Planes, pixels: str) -> VideoFrame:
    return VideoFrame.from_dlpack(tuple(planes), pixels)


def interleaved(planes: Planes) -> tuple[np.ndarray, np.ndarray]:
    return planes[0], np.stack(planes[1:], axis=-1)


def on_gpu(planes: Planes, _: str) -> VideoFrame:
    copies = [torch.from_numpy(plane).cuda() for plane in interleaved(planes)]
    return VideoFrame.from_dlpack(tuple(c.__dlpack__() for c in copies), "nv12")


def read(frame: VideoFrame) -> Planes:
    if frame.format.name == "cuda":
        luma, colour = (torch.from_dlpack(p.__dlpack__()).cpu().numpy() for p in frame.planes)
        return luma, colour[..., 0], colour[..., 1]
    luma, blue, red = (np.from_dlpack(plane).copy() for plane in frame.planes)
    return luma, blue, red


DEVICES = [
    pytest.param(CpuResampler, planar, id="cpu"),
    pytest.param(GpuResampler, on_gpu, marks=pytest.mark.cuda, id="gpu"),
]
Resampler = type[CpuResampler] | type[GpuResampler]
Store = Callable[[Planes, str], VideoFrame]


def grid(width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    columns, rows = np.meshgrid(np.arange(width), np.arange(height))
    return np.stack([columns, rows], axis=-1).astype(np.float32)


def slope(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A brightness that says where on the stored picture it was taken."""
    return 40 + 1.5 * x + 2.0 * y


def assert_taken_from(drawn: np.ndarray, expected: np.ndarray) -> None:
    """Rounding errors go both ways. A quarter of a pixel changes the mean by 0.37 or more."""
    difference = drawn - expected
    assert abs(difference).max() < 1.5
    assert abs(difference.mean()) < 0.1


def sloping_picture() -> Planes:
    """All planes show the same slope. The colours lie at (2i, 2j + 0.5), as in H.264."""
    columns, rows = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    luma = slope(columns, rows)
    colour = slope(columns[::2, ::2], rows[::2, ::2] + 0.5)
    planes = [np.round(plane).astype(np.uint8) for plane in (luma, colour, 255 - colour)]
    return planes[0], planes[1], planes[2]


@pytest.mark.parametrize(("resampler", "store"), DEVICES)
def test_brightness_and_colour_come_from_the_same_place(
    resampler: Resampler, store: Store
) -> None:
    x, y = np.moveaxis(grid(48, 32), -1, 0)
    # Turned, enlarged and bent, inside the stored picture.
    chosen = np.stack([8 + 0.9 * x + 0.1 * y, 6 + 0.002 * x**2 + 0.8 * y], axis=-1)
    resampling = Resampling(chosen.astype(np.float32))
    luma, blue, red = read(resampler(resampling)(store(sloping_picture(), "yuv420p")))
    assert luma.shape == (32, 48) and blue.shape == red.shape == (16, 24)
    assert_taken_from(luma, slope(chosen[..., 0], chosen[..., 1]))
    # The new colours stand for the places (2i, 2j + 0.5) of the new picture.
    centres = (chosen[::2, ::2] + chosen[1::2, ::2]) / 2
    expected = slope(centres[..., 0], centres[..., 1])
    assert_taken_from(blue, expected)
    assert_taken_from(red, 255 - expected)


@pytest.mark.parametrize(("resampler", "store"), DEVICES)
def test_the_own_positions_leave_every_sample_as_it_is(
    resampler: Resampler, store: Store
) -> None:
    random = np.random.default_rng(3)
    sizes = ((HEIGHT, WIDTH), (HEIGHT // 2, WIDTH // 2), (HEIGHT // 2, WIDTH // 2))
    stored = tuple(random.integers(0, 256, size, np.uint8) for size in sizes)
    drawn = read(resampler(Resampling(grid()))(store(stored, "yuv420p")))
    for before, after in zip(stored, drawn, strict=True):
        np.testing.assert_array_equal(after, before)


@pytest.mark.parametrize(("resampler", "store"), DEVICES)
@pytest.mark.parametrize(
    ("range_", "black"), [(ColorRange.JPEG, 0), (ColorRange.MPEG, 16), (ColorRange.UNSPECIFIED, 16)]
)
def test_the_outside_is_black_in_the_range_of_the_camera(
    resampler: Resampler, store: Store, range_: ColorRange, black: int
) -> None:
    frame = store(sloping_picture(), "yuv420p")
    frame.color_range, frame.colorspace = range_, Colorspace.ITU709
    drawn = resampler(Resampling(grid() + np.float32([WIDTH + 8, 0])))(frame)
    assert (drawn.color_range, drawn.colorspace) == (range_, Colorspace.ITU709)
    for plane, value in zip(read(drawn), (black, 128, 128), strict=True):
        assert (plane == value).all()


def test_the_name_of_the_pixels_can_say_that_the_range_is_full() -> None:
    drawn = CpuResampler(Resampling(grid() + WIDTH))(planar(sloping_picture(), "yuvj420p"))
    assert drawn.format.name == "yuvj420p"
    assert (read(drawn)[0] == 0).all()


def test_interleaved_colours_are_drawn_like_separate_ones() -> None:
    resampling = Resampling(grid(32, 32) * np.float32([1.3, 0.7]) + 5)
    planes = sloping_picture()
    separate = read(CpuResampler(resampling)(planar(planes, "yuv420p")))
    frame = CpuResampler(resampling)(VideoFrame.from_dlpack(interleaved(planes), "nv12"))
    luma, colour = (np.from_dlpack(plane) for plane in frame.planes)
    for one, other in zip(separate, (luma, colour[..., 0], colour[..., 1]), strict=True):
        np.testing.assert_array_equal(one, other)


@pytest.mark.parametrize(
    "positions", [grid(63, 48), grid(64, 47), grid()[..., :1], np.full_like(grid(), np.nan)]
)
def test_a_table_that_does_not_describe_a_picture_is_refused(positions: np.ndarray) -> None:
    with pytest.raises(ValueError, match="positions must be|needs a position"):
        Resampling(positions)


@pytest.mark.parametrize(("resampler", "store"), DEVICES)
def test_black_does_not_shine_through_to_the_edge_of_an_enlarged_picture(
    resampler: Resampler, store: Store
) -> None:
    """The edges of the pictures meet, so the first new pixels lie before the first centre."""
    stored: Planes = (
        np.full((HEIGHT, WIDTH), 200, np.uint8),
        np.full((HEIGHT // 2, WIDTH // 2), 90, np.uint8),
        np.full((HEIGHT // 2, WIDTH // 2), 170, np.uint8),
    )
    border = 8
    positions = (grid(4 * WIDTH + 2 * border, 4 * HEIGHT + 2 * border) - border + 0.5) / 4 - 0.5
    drawn = read(resampler(Resampling(positions.astype(np.float32)))(store(stored, "yuv420p")))
    for plane, inside, black, part in zip(drawn, (200, 90, 170), (16, 128, 128), (1, 2, 2), strict=True):
        edge = border // part
        assert (plane[edge:-edge, edge:-edge] == inside).all()
        plane[edge:-edge, edge:-edge] = black
        assert (plane == black).all()


@pytest.mark.parametrize(
    ("error", "expected", "reason"),
    [
        (torch.OutOfMemoryError("CUDA out of memory"), GpuVideoMemoryTaken, "空きメモリ"),
        # What the driver says when it needs memory that torch did not ask for.
        (torch.AcceleratorError("CUDA error: out of memory", 2), GpuVideoMemoryTaken, "空きメモリ"),
        (torch.AcceleratorError("CUDA error: unknown error", 999), GpuVideoUnavailable, "unknown"),
        (AssertionError("Torch not compiled with CUDA enabled"), GpuVideoUnavailable, "compiled"),
        (RuntimeError("No CUDA GPUs are available"), GpuVideoUnavailable, "No CUDA GPUs"),
    ],
    ids=["full", "full for the driver", "broken", "torch without CUDA", "torch without GPU"],
)
def test_a_full_gpu_is_told_apart_from_one_that_cannot_draw(
    monkeypatch: pytest.MonkeyPatch, error: Exception, expected: type[Exception], reason: str
) -> None:
    """The caller waits for a full one, and otherwise takes the CPU or stops."""

    def fail() -> None:
        raise error

    monkeypatch.setattr(torch.cuda, "init", fail)
    with pytest.raises(GpuVideoUnavailable, match=reason) as caught:
        GpuResampler(Resampling(grid()))(planar(sloping_picture(), "yuv420p"))
    assert type(caught.value) is expected


def test_a_mistake_in_the_program_is_not_taken_for_a_missing_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_: object) -> None:
        raise RuntimeError("The size of tensor a must match the size of tensor b")

    monkeypatch.setattr(GpuResampler, "_load_tables", fail)
    with pytest.raises(RuntimeError, match="must match"):
        GpuResampler(Resampling(grid()))(planar(sloping_picture(), "yuv420p"))
