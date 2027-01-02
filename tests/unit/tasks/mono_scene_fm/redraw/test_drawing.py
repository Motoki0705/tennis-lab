"""Pixels, colours and refusals of the drawing. The GPU job runs the same known squares."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import torch
from torch import Tensor

from src.tasks.mono_scene_fm.features import encoders
from src.tasks.mono_scene_fm.features.backbones import backbone
from src.tasks.mono_scene_fm.redraw.marks import LOOK, Marks
from src.tasks.mono_scene_fm.redraw.raster import (
    Camera,
    TorchRasterizer,
    clip_matrix,
    inside,
)
from src.tasks.mono_scene_fm.redraw.scene import DrawnScene, Redraw, mix, ring
from src.tasks.mono_scene_fm.redraw.timing import known_pixels

CAMERA = Camera(
    torch.tensor([[700.0, 0, 380], [0, 650.0, 220], [0, 0, 1]]),
    torch.eye(3),
    torch.zeros(3),
)
SINGLES = (True, False, True, False)


def test_known_squares_and_the_nearer_player() -> None:
    assert (
        known_pixels(lambda faces, _: TorchRasterizer(faces), torch.device("cpu")) == []
    )


def test_the_known_squares_notice_half_a_pixel() -> None:
    class Shifted(TorchRasterizer):
        def __call__(self, view: Tensor, drawn: Tensor, camera: Camera) -> Tensor:
            K = camera.K.clone()
            K[0, 2] += 0.5
            return super().__call__(view, drawn, camera._replace(K=K))

    assert known_pixels(lambda faces, _: Shifted(faces), torch.device("cpu"))


def test_clip_space_of_an_opencv_image() -> None:
    # The centres of the first and the last pixel, 5 m and 40 m away.
    pixel = torch.tensor([[0.0, 0, 1], [767, 447, 1]]) * torch.tensor([[5.0], [40]])
    view = pixel @ CAMERA.K.inverse().T
    matrix = clip_matrix(CAMERA)
    x, y, z, w = (view @ matrix[:, :3].T + matrix[:, 3]).T
    torch.testing.assert_close(w, torch.tensor([5.0, 40]))
    torch.testing.assert_close(x / w, torch.tensor([1 / 768 - 1, 1 - 1 / 768]))
    torch.testing.assert_close(y / w, torch.tensor([1 / 448 - 1, 1 - 1 / 448]))
    assert -1 < z[0] / w[0] < z[1] / w[1] < 1


def test_a_player_partly_behind_the_camera_is_left_out() -> None:
    square = torch.tensor([[-1.0, -1, 5], [1, -1, 5], [1, 1, 5], [-1, 1, 5]])
    behind = square.clone()
    behind[0, 2] = -5
    view = torch.stack((square + torch.tensor([0, 0, 5.0]), behind))[None]
    drawn = inside(view)
    assert drawn.tolist() == [[True, False]]
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]])
    owner = TorchRasterizer(faces)(view, drawn, CAMERA)
    assert owner.unique().tolist() == [0, 1]
    assert owner[0, 220, 380] == 1


def test_opacity_and_colours_follow_the_slots() -> None:
    frames = torch.full((1, 448, 768, 3), 100, dtype=torch.uint8)
    owner = torch.zeros(1, 448, 768, dtype=torch.uint8)
    owner[0, 0, :2] = torch.tensor([1, 2], dtype=torch.uint8)
    # (65 * 100 + 35 * 255) / 100 = 154.25. The far single player is blue, as in doubles.
    drawn = mix(frames, owner, SINGLES)[0, 0, :3].tolist()
    assert drawn == [[154, 65, 65], [65, 65, 154], [100, 100, 100]]


def test_the_ring_leaves_the_ball_and_needs_it_in_front() -> None:
    frames = torch.full((2, 448, 768, 3), 9, dtype=torch.uint8)
    # Pixel (450, 285) at 7 m, and the same line behind the camera.
    ball = torch.tensor([[0.7, 0.7, 7.0], [-0.7, -0.7, -7.0]])
    marked = (ring(frames, ball, CAMERA) == torch.tensor([255, 0, 255])).all(-1)
    assert not marked[1].any()
    v, u = marked[0].nonzero(as_tuple=True)
    distance = torch.hypot(u - 450.0, v - 285.0)
    assert distance.min() == 6 and distance.max() == 8
    assert marked[0, 285, [456, 458, 442]].all()
    assert not marked[0, 285, [450, 455, 459]].any()


class Fake(torch.nn.Module):
    """One value per 2 x 16 x 16 patch, plus the length of the window."""

    def forward(self, x: Tensor) -> Tensor:
        step = min(2, x.shape[2])
        grid = torch.nn.functional.avg_pool3d(x, (step, 16, 16)).mean(1)
        return (grid.flatten(1) + x.shape[2])[..., None].expand(-1, -1, 768)


def scene(times: int) -> DrawnScene:
    return DrawnScene(
        torch.tensor([0.0, 0, 9]).expand(times, 3),
        torch.tensor([[-1.0, 0, 8], [1, 0, 9]]).expand(times, 2, 3),
        torch.eye(3).expand(times, 2, 22, 3, 3),
        torch.zeros(2, 10),
        torch.ones(2),
    )


@pytest.fixture
def redraw() -> Redraw:
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]])
    corners = torch.tensor(
        [[-0.2, -0.5, 0], [0.2, -0.5, 0], [0.2, 0.5, 0], [-0.2, 0.5, 0]]
    )

    def bodies(pelvis: Tensor, *_: Tensor) -> Tensor:
        return pelvis[..., None, :] + corners

    placed: Any = bodies
    return Redraw(
        backbone("vjepab"), Fake().eval(), placed, TorchRasterizer(faces), batch=32
    )


def test_one_call_draws_from_the_clean_video_and_keeps_the_windows(
    redraw: Redraw,
) -> None:
    frames = torch.randint(0, 256, (71, 448, 768, 3), dtype=torch.uint8)
    clean = frames.clone()
    grid = redraw(scene(71), CAMERA, frames, SINGLES)
    assert grid.shape == (36, 28, 48, 768) and grid.dtype == torch.bfloat16
    assert torch.equal(frames, clean)
    assert torch.equal(grid, redraw(scene(71), CAMERA, frames, SINGLES))
    # Without a drawing it is the path of the stored features, byte for byte.
    config = redraw.config
    with torch.autocast("cpu", dtype=torch.bfloat16):
        stored, _ = encoders.encode_video(
            config, 71, lambda i, j: encoders.forward(config, Fake(), frames[i:j])
        )
    assert torch.equal(redraw.encode(frames), stored)
    changed = (grid != stored).any(-1).any(0)
    # Players at columns 292 and 457, 81 and 72 rows tall, and the ring at (380, 220).
    assert changed[13, [18, 28, 23]].all()
    assert not changed[:8].any() and not changed[20:].any()


def noise(times: int) -> Tensor:
    rng = torch.Generator().manual_seed(0)
    shape = times, 448, 768, 3
    return torch.randint(0, 256, shape, dtype=torch.uint8, generator=rng)


def marks(event: list[list[float]], hitter: list[list[float]]) -> Marks:
    return Marks(torch.tensor(event), torch.tensor(hitter))


def test_without_marks_the_drawing_is_that_of_the_players_and_the_ring(
    redraw: Redraw,
) -> None:
    now, frames = scene(2), noise(2)
    view = CAMERA.view(redraw.bodies(now.pelvis, now.rotation, now.betas, now.scale))
    owner = redraw.rasterizer(view, inside(view), CAMERA)
    before = ring(mix(frames, owner, SINGLES), now.ball, CAMERA)
    assert torch.equal(redraw.draw(now, CAMERA, frames, SINGLES), before)
    nothing = marks([[0, 0, 0]] * 2, [[0, 0]] * 2)
    assert torch.equal(redraw.draw(now, CAMERA, frames, SINGLES, nothing), before)


def test_marks_belong_to_their_time_and_player_and_leave_the_ball(
    redraw: Redraw,
) -> None:
    """The ball is at (380, 220). In the third frame the second player stands behind it,
    in the columns 379 to 409: 0.4 m wide at 9 m, and 0.18 m to the right."""
    now, frames = scene(3), noise(3)
    pelvis = now.pelvis.clone()
    pelvis[2, 1, 0] = 0.18
    now = replace(now, pelvis=pelvis)
    said = marks([[0, 0, 0], [0, 1, 0], [1, 0, 0]], [[0, 0], [0, 0], [0, 1]])
    plain = redraw.draw(now, CAMERA, frames, SINGLES)
    drawn = redraw.draw(now, CAMERA, frames, SINGLES, said)
    changed = (drawn != plain).any(-1)
    v, u = torch.meshgrid(torch.arange(448), torch.arange(768), indexing="ij")
    distance = torch.hypot(u - 380.0, v - 220.0)
    assert not changed[0].any()
    # The bounce is below the ball, with nothing around a player.
    assert changed[1, 237, 380] and not changed[1, distance > LOOK.reach[1]].any()
    assert not changed[1, :220].any()
    # The line of the second player crosses the ring, and both stay as they were.
    assert changed[2, 203, 380] and not changed[2, distance <= 8].any()
    line = changed[2] & (distance > LOOK.reach[1])
    columns = line.nonzero()[:, 1]
    assert columns.min() == 377 and columns.max() == 411
    assert (drawn[2][line].int() - plain[2][line].int() >= 0).all()
    # Time by time it is the same.
    redraw.batch = 1
    assert torch.equal(redraw.draw(now, CAMERA, frames, SINGLES, said), drawn)


def test_no_marks_around_a_ball_behind_the_camera_or_beyond_the_border(
    redraw: Redraw,
) -> None:
    now, frames = scene(2), noise(2)
    # Behind the camera, where K alone would give the pixel (370, 215). And at the column
    # -10: half of the marks is beyond the border.
    ball = torch.tensor([[0.8, 0.5, -0.5], [-390 * 9 / 700, 0, 9]])
    now = replace(now, ball=ball)
    said = marks([[1, 1, 1]] * 2, [[0, 0]] * 2)
    plain = redraw.draw(now, CAMERA, frames, SINGLES)
    changed = (redraw.draw(now, CAMERA, frames, SINGLES, said) != plain).any(-1)
    assert not changed[0].any()
    assert changed[1, 220, 1:14].all() and not changed[1, :, 15:].any()


def test_the_encoder_reads_the_marks(redraw: Redraw) -> None:
    frames = torch.zeros(8, 448, 768, 3, dtype=torch.uint8)
    said = marks([[0, 0, 1]] * 8, [[0, 0]] * 8)
    plain = redraw(scene(8), CAMERA, frames, SINGLES)
    changed = (redraw(scene(8), CAMERA, frames, SINGLES, said) != plain).any(-1)
    # The ball is in row 13 and column 23, and the net has its marks on both sides.
    assert changed[:, 13, 22].all() and changed[:, 13, 24].all()
    assert not changed[:, :12].any() and not changed[:, :, 26:].any()


def test_marks_of_other_players_stop(redraw: Redraw) -> None:
    said = marks([[0.5, 0, 0]] * 2, [[0.5, 0, 0, 0]] * 2)
    with pytest.raises(ValueError, match=r"\[2,2\]"):
        redraw(scene(2), CAMERA, noise(2), SINGLES, said)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: s.pelvis.__setitem__((0, 0, 0), float("nan")), "finite"),
        (lambda s: s.scale.__setitem__(1, float("inf")), "finite"),
    ],
)
def test_a_scene_that_is_not_finite_stops(
    redraw: Redraw, change: Callable[[DrawnScene], None], message: str
) -> None:
    bad = DrawnScene(*(v.clone() for v in vars(scene(2)).values()))
    change(bad)
    frames = torch.zeros(2, 448, 768, 3, dtype=torch.uint8)
    with pytest.raises(ValueError, match=message):
        redraw(bad, CAMERA, frames, SINGLES)


def test_other_players_or_frames_stop(redraw: Redraw) -> None:
    frames = torch.zeros(2, 448, 768, 3, dtype=torch.uint8)
    with pytest.raises(ValueError, match="4 players"):
        redraw(scene(2), CAMERA, frames, (True,) * 4)
    with pytest.raises(ValueError, match="uint8"):
        redraw(scene(2), CAMERA, frames.float(), SINGLES)
