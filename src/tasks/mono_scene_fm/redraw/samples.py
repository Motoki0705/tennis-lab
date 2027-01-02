"""One sheet with the marks side by side, to choose ``marks.LOOK`` by eye.

The court is computed and the players are the bare body model, so the sheet shows nobody.

    .venv/bin/python -m src.tasks.mono_scene_fm.redraw.samples \
        --checkpoints ckpt --output outputs/mono_scene_fm/redraw/marks.png
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor

from src.utils.geometry.rotation_conversions import axis_angle_to_matrix
from src.utils.schema.court import (
    HALF_DOUBLES_WIDTH,
    HALF_LENGTH,
    HALF_SINGLES_WIDTH,
    NET_HEIGHT_CENTER,
    NET_POST_OFFSET_X,
    SERVICE_LINE_DISTANCE,
)

from ..features.backbones import backbone
from ..models.transformer import PlayerSlots
from .body import Bodies
from .marks import LOOK, Look, Marks
from .raster import HEIGHT, WIDTH, Camera, TorchRasterizer
from .scene import DrawnScene, Redraw

FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
STRENGTHS = (0.2, 0.5, 1.0)
EVERYONE = (True,) * 4
# Every candidate is one change of the recommended look.
MARKS = {
    "案1 弧：打球は上、バウンドは下、ネットは左右": LOOK,
    "案2 同心の輪：内から打球・バウンド・ネット": replace(LOOK, shape="rings"),
    "案3 記号：打球は×、バウンドは▲、ネットは縦棒": replace(LOOK, shape="signs"),
}
OUTLINES = {
    "案1 体の外側に白 2 px": LOOK,
    "案2 体の内側に白 2 px": replace(LOOK, outline="inside"),
    "案3 体の内側に選手の色 2 px": replace(
        LOOK, outline="inside", outline_colour=None, outline_opacity=100
    ),
}


def camera() -> Camera:
    """High behind a baseline. A near player is some 150 pixels tall, a far one 60."""
    place, at = torch.tensor([0.0, -26.0, 8.0]), torch.tensor([0.0, -4.0, 0.0])
    ahead = torch.nn.functional.normalize(at - place, dim=0)
    right = torch.tensor([1.0, 0, 0])
    R = torch.stack((right, torch.linalg.cross(ahead, right), ahead))
    K = torch.tensor([[1150.0, 0, 383.5], [0, 1150.0, 223.5], [0, 0, 1]])
    return Camera(K, R, -R @ place)


def court(view: Camera) -> Tensor:
    """[448,768,3] uint8: a blue court with its lines and net, and a little noise."""
    v, u = torch.meshgrid(
        torch.arange(HEIGHT).float(), torch.arange(WIDTH).float(), indexing="ij"
    )
    rays = torch.stack((u, v, torch.ones_like(u)), -1) @ view.K.inverse().T @ view.R
    place = -view.t @ view.R
    far = torch.where(rays[..., 2] < -1e-3, -place[2] / rays[..., 2], 1e4)
    x, y = (place[i] + far * rays[..., i] for i in range(2))
    wide, long = x.abs(), y.abs()
    picture = torch.tensor([64.0, 110, 84]).expand(HEIGHT, WIDTH, 3).clone()
    picture[(wide <= HALF_DOUBLES_WIDTH) & (long <= HALF_LENGTH)] = torch.tensor(
        [52.0, 88, 140]
    )
    across = wide <= HALF_DOUBLES_WIDTH
    lines = (
        (across & ((long - HALF_LENGTH).abs() <= 0.05))
        | ((long <= HALF_LENGTH) & ((wide - HALF_DOUBLES_WIDTH).abs() <= 0.025))
        | ((long <= HALF_LENGTH) & ((wide - HALF_SINGLES_WIDTH).abs() <= 0.025))
        | (
            (wide <= HALF_SINGLES_WIDTH)
            & ((long - SERVICE_LINE_DISTANCE).abs() <= 0.05)
        )
        | ((wide <= 0.025) & (long <= SERVICE_LINE_DISTANCE))
    )
    picture[lines] = 225.0
    picture[long > HALF_LENGTH + 7] = torch.tensor([38.0, 52, 60])
    # The net stands in the plane y = 0.
    there = -place[1] / rays[..., 1]
    beside, above = (place[i] + there * rays[..., i] for i in (0, 2))
    net = (beside.abs() <= HALF_DOUBLES_WIDTH + NET_POST_OFFSET_X) & (above >= 0)
    picture[net & (above <= NET_HEIGHT_CENTER)] *= 0.72
    picture[net & ((above - NET_HEIGHT_CENTER + 0.035).abs() <= 0.035)] = 215.0
    noise = torch.randn(HEIGHT, WIDTH, 1, generator=torch.Generator().manual_seed(0))
    return (picture + 4 * noise).clamp(0, 255).round().to(torch.uint8)


def pose(swing: bool) -> Tensor:
    """[22,3] axis angles of the body model, whose arms point to the sides at rest."""
    bent = torch.zeros(22, 3)
    bent[[1, 2], 0], bent[[4, 5], 0], bent[[7, 8], 0] = -0.5, 0.9, -0.4
    bent[1, 2], bent[2, 2], bent[3, 0] = 0.25, -0.25, 0.25
    bent[16], bent[17] = torch.tensor([0.0, -0.5, -0.9]), torch.tensor([0.0, 0.5, 0.9])
    bent[18], bent[19] = torch.tensor([0.0, -1.1, 0]), torch.tensor([0.0, 1.1, 0])
    if swing:
        bent[3, 1], bent[17] = -0.4, torch.tensor([0.0, 0.3, 0.1])
        bent[19] = torch.tensor([0.0, 0.3, 0.0])
    return bent


class Moment(NamedTuple):
    """One picture of four players, and the probabilities in it."""

    ball: tuple[float, float, float]
    places: Sequence[tuple[float, float]]  # of the pelvis
    event: Sequence[float]
    hitter: Sequence[float] = (0, 0, 0, 0)


APART = ((2.6, -11.5), (-2.8, -9.0), (-2.2, 11.0), (2.4, 9.0))
# The second player stands right behind the first, seen from the camera.
OVERLAP = ((0.55, -11.2), (0.2, -10.0), (-2.2, 11.0), (2.4, 9.0))
CUT = ((4.95, -12.2), (-2.8, -9.0), (-2.2, 11.0), (2.4, 9.0))
REACHED = (3.45, -11.5, 1.3)  # by the first player of APART
GROUND, TAPE = (1.5, -4.6, 0.033), (-0.9, 0.0, 0.93)


def players(moments: Sequence[Moment], slots: PlayerSlots) -> DrawnScene:
    who = [i for i, there in enumerate(slots) if there]
    upright = axis_angle_to_matrix(torch.tensor([torch.pi / 2, 0, 0]))
    turned = axis_angle_to_matrix(torch.tensor([0, 0, torch.pi]))
    rotation = torch.stack([axis_angle_to_matrix(pose(i in (0, 2))) for i in who])
    rotation[:, 0] = torch.stack([turned @ upright if i < 2 else upright for i in who])
    pelvis = torch.tensor([[(*m.places[i], 0.88) for i in who] for m in moments])
    return DrawnScene(
        torch.tensor([m.ball for m in moments]),
        pelvis,
        rotation.expand(len(moments), -1, -1, -1, -1),
        torch.zeros(len(who), 10),
        torch.ones(len(who)),
    )


Picture: TypeAlias = NDArray[np.uint8]
Draw: TypeAlias = Callable[[Sequence[Moment], PlayerSlots, Look], Picture]


def painter(checkpoints: Path) -> Draw:
    bodies = Bodies(checkpoints)
    rasterizer = TorchRasterizer(bodies.faces)
    view = camera()
    empty = court(view)

    def draw(moments: Sequence[Moment], slots: PlayerSlots, look: Look) -> Picture:
        who = [i for i, there in enumerate(slots) if there]
        redraw = Redraw(
            backbone("vjepab"),
            torch.nn.Identity().eval(),
            bodies,
            rasterizer,
            batch=4,
            look=look,
        )
        marks = Marks(
            torch.tensor([m.event for m in moments]).float(),
            torch.tensor([[m.hitter[i] for i in who] for m in moments]).float(),
        )
        frames = empty.expand(len(moments), -1, -1, -1).contiguous()
        found = redraw.draw(players(moments, slots), view, frames, slots, marks)
        result: Picture = found.numpy()
        return result

    return draw


def pixel(point: Sequence[float]) -> tuple[int, int]:
    view = camera()
    u, v, z = (view.K @ view.view(torch.tensor(point))).tolist()
    return round(u / z), round(v / z)


def crop(
    picture: Picture, centre: tuple[int, int], size: tuple[int, int], zoom: int
) -> Image.Image:
    """Inside the image, so a place near its border is not in the middle."""
    left = min(max(centre[0] - size[0] // 2, 0), WIDTH - size[0])
    top = min(max(centre[1] - size[1] // 2, 0), HEIGHT - size[1])
    part = Image.fromarray(picture[top : top + size[1], left : left + size[0]])
    return part.resize((size[0] * zoom, size[1] * zoom), Image.Resampling.NEAREST)


def patches(
    picture: Picture, centre: tuple[int, int], size: tuple[int, int], zoom: int
) -> Image.Image:
    """The same with the borders of the patches that the encoder reads."""
    lined = picture.copy()
    lined[::16], lined[:, ::16] = 0, 0
    return crop(lined, centre, size, zoom)


class Row(NamedTuple):
    title: str
    cells: list[tuple[str, Image.Image]]


def contact_rows(draw: Draw) -> Iterable[Row]:
    places = (REACHED, GROUND, TAPE)
    names = ("打球", "バウンド", "ネット")
    size, zoom = (64, 64), 3
    for title, look in MARKS.items():
        moments, captions = [], []
        for kind, (name, place) in enumerate(zip(names, places, strict=True)):
            for p in STRENGTHS:
                event = [p * (i == kind) for i in range(3)]
                moments.append(Moment(place, APART, event))
                captions.append(f"{name} {p}")
        moments.append(Moment(GROUND, APART, (1.0, 1.0, 1.0)))
        pictures = draw(moments, EVERYONE, look)
        cells = [
            (caption, crop(picture, pixel(moment.ball), size, zoom))
            for caption, moment, picture in zip(
                captions, moments, pictures, strict=False
            )
        ]
        at = pixel(GROUND)
        cells.append(("3 つとも 1.0", crop(pictures[-1], at, size, zoom)))
        cells.append(("16 px の格子", patches(pictures[-1], at, size, zoom)))
        yield Row(title, cells)


def outline_rows(draw: Draw) -> Iterable[Row]:
    away = (4.6, 3.0, 0.4)  # the ball, out of the crops
    cases = (
        ("手前の選手", APART, 0, (124, 168), 2),
        ("奥の選手", APART, 2, (62, 84), 4),
    )
    for title, look in OUTLINES.items():
        cells = []
        shown = [
            (f"{name} {p}", places, who, p, size, zoom)
            for name, places, who, size, zoom in cases
            for p in STRENGTHS
        ] + [
            ("重なり、後ろが打者", OVERLAP, 1, 1.0, (124, 168), 2),
            ("重なり、前が打者", OVERLAP, 0, 1.0, (124, 168), 2),
            ("画面の端", CUT, 0, 1.0, (124, 168), 2),
        ]
        for caption, places, who, p, size, zoom in shown:
            hitter = [p * (i == who) for i in range(4)]
            moment = Moment(away, places, (p, 0, 0), hitter)
            picture = draw([moment], EVERYONE, look)[0]
            at = pixel((*places[who], 0.9))
            cells.append((caption, crop(picture, at, size, zoom)))
        yield Row(title, cells)


def whole_rows(draw: Draw) -> Iterable[Row]:
    """Whole pictures at their own size."""
    hits = Moment(REACHED, APART, (0.9, 0.05, 0.02), (0.85, 0.05, 0, 0))
    behind = Moment((0.75, -9.8, 1.75), OVERLAP, (0.9, 0, 0), (0.3, 0.6, 0, 0))
    side = Moment((4.95, -11.9, 2.0), CUT, (0.8, 0.3, 0), (0.8, 0, 0, 0))
    for title, look in MARKS.items():
        alone = draw([hits], (True, False, False, False), look)[0]
        four = draw([behind, side], EVERYONE, look)
        captions = (
            "1 人、打球 0.9・打者 0.85",
            "4 人、重なり。打球 0.9・打者は後ろ 0.6／前 0.3",
            "4 人、画面の端。打球 0.8・バウンド 0.3・打者 0.8",
        )
        yield Row(
            title,
            [
                (caption, Image.fromarray(picture))
                for caption, picture in zip(captions, (alone, *four), strict=True)
            ],
        )


def sheet(parts: Sequence[tuple[str, Iterable[Row]]]) -> Image.Image:
    large, small = (ImageFont.truetype(str(FONT), n) for n in (30, 17))
    gap, left = 8, 8
    rows = [(heading, list(part)) for heading, part in parts]
    every = [row for _, part in rows for row in part]
    width = 2 * left + max(
        sum(cell.width + gap for _, cell in row.cells) - gap for row in every
    )
    height = sum(
        54 + sum(row.cells[0][1].height + 58 for row in part) for _, part in rows
    )
    page = Image.new("RGB", (width, height), (250, 250, 250))
    pen, top = ImageDraw.Draw(page), 0
    for heading, part in rows:
        pen.text((left, top + 6), heading, (20, 20, 20), large)
        top += 54
        for row in part:
            pen.text((left, top), row.title, (20, 20, 20), small)
            x = left
            for caption, cell in row.cells:
                pen.text((x, top + 24), caption, (90, 90, 90), small)
                page.paste(cell, (x, top + 48))
                x += cell.width + gap
            top += row.cells[0][1].height + 58
    return page


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw = painter(args.checkpoints)
    page = sheet(
        (
            ("イベントの印（3 倍に拡大）", contact_rows(draw)),
            ("打者の輪郭（手前は 2 倍、奥は 4 倍に拡大）", outline_rows(draw)),
            ("そのままの大きさ（768×448）", whole_rows(draw)),
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    page.save(args.output)
    print(f"{args.output}: {page.width} x {page.height}")


if __name__ == "__main__":
    main()
