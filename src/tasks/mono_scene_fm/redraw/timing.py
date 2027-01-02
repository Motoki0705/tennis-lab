"""What a redrawn clip costs, part by part, and whether it is drawn where it should be.

The scenes are the labels, for their size alone. Nothing is trained or stored.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable
from contextlib import closing
from functools import cached_property, partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, NamedTuple

import torch
from torch import Tensor

from ..allmatch.inputs import AllMatchInputs, occupied
from ..allmatch.teacher import AllMatchTeacher
from ..features import encoders
from ..features.backbones import backbone
from ..features.inputs import Row, decode_video
from ..features.paths import shared_feature_directory
from ..features.prefill import differences
from ..generate_dataset.inputs import Arrays
from ..models.state import Scene
from ..models.transformer import PlayerSlots
from ..training.disk import SharedDisk
from ..training.usage import ram_available
from .bench import measure, run_items
from .body import Bodies
from .film import VERSION as FRAMES
from .film import Film, Frames, restore
from .marks import Marks
from .raster import (
    HEIGHT,
    WIDTH,
    Camera,
    CudaRasterizer,
    Rasterizer,
    TorchRasterizer,
    inside,
)
from .scene import DrawnScene, Redraw, mix, ring

DISAGREEMENT = 0.02  # of the drawn pixels: nvdiffrast rounds corners to 1/16 pixel


def known_pixels(
    make: Callable[[Tensor, int], Rasterizer], device: torch.device
) -> list[str]:
    """Squares 2.8 pixels wide around pixel centres, so each covers exactly 3 x 3.

    A half-pixel shift, a flipped axis or a skipped column changes the nine pixels. The
    second player stands behind the first at one of the places, and in front at another.
    """
    K = torch.tensor([[700.0, 0, 380.5], [0, 650.0, 221.25], [0, 0, 1]], device=device)
    camera = Camera(K, torch.eye(3, device=device), torch.zeros(3, device=device))
    places = torch.tensor(
        [[100, 50], [700, 400], [1, 1], [766, 446], [0, 200], [383, 224]],
        device=device,
        dtype=torch.float32,
    )
    corners = torch.tensor([[-1.4, -1.4], [1.4, -1.4], [1.4, 1.4], [-1.4, 1.4]])
    pixels = places[:, None] + corners.to(device)
    rays = (torch.cat((pixels, torch.ones_like(pixels[..., :1])), -1)) @ K.inverse().T
    depth = torch.tensor([[10.0, 20], [20, 10], [5, 30], [5, 30], [9, 40], [40, 9]])
    view = rays[:, None] * depth.to(device)[..., None, None]
    drawn = inside(view)
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32, device=device)
    owner = make(faces, 4)(view, drawn, camera).cpu()
    expected = torch.zeros(len(places), HEIGHT, WIDTH, dtype=torch.uint8)
    for i, (u, v) in enumerate(places.int().tolist()):
        front = int(depth[i].argmin()) + 1
        expected[i, max(v - 1, 0) : v + 2, max(u - 1, 0) : u + 2] = front
    wrong = (owner != expected).flatten(1).sum(1).tolist()
    return [f"{wrong} pixels differ from the known squares"] if any(wrong) else []


class Scheduled(NamedTuple):
    view: int
    mirrored: bool


class Bench:
    def __init__(self, allmatch: Path, cache: Path, checkpoints: Path):
        self.source = AllMatchInputs(allmatch / "inputs", allmatch / "videos")
        self.teacher = AllMatchTeacher(self.source, allmatch / "teacher")
        self.cache, self.checkpoints = cache, checkpoints
        self.device = torch.device("cuda")
        train = [r for r in self.source.rows if r["split"] == "train"]
        self.train = sorted(train, key=lambda r: r["frames"])
        doubles = [r for r in self.train if r["players_per_side"] == 2]
        self.rows = {
            "shortest": self.train[0],
            "middle": self.train[len(train) // 2],
            "longest_doubles": doubles[-1],
            "longest": self.train[-1],
        }
        self.decoded: dict[str, Tensor] = {}
        self._bodies: Bodies | None = None

    @property
    def bodies(self) -> Bodies:
        if self._bodies is None:
            self._bodies = Bodies(self.checkpoints)
            self._bodies.to(self.device)
        return self._bodies

    @cached_property
    def encoder(self) -> Any:
        model, _ = encoders.load(backbone("vjepab"), self.cache)
        return model.eval().requires_grad_(False).to(self.device)

    @cached_property
    def nvdiffrast(self) -> CudaRasterizer:
        vertices = len(self.bodies.model.v_template)
        return CudaRasterizer(self.bodies.faces, vertices, self.device)

    @cached_property
    def redraw(self) -> Redraw:
        return Redraw(backbone("vjepab"), self.encoder, self.bodies, self.nvdiffrast)

    def table(self, name: str) -> Arrays:
        return self.source.read(self.rows[name])

    def frames(self, name: str) -> Tensor:
        if name not in self.decoded:
            row, table = self.rows[name], self.table(name)
            path = self.source.video(row).verify()
            self.decoded[name] = torch.from_numpy(decode_video(path, row, table))
        return self.decoded[name].to(self.device)

    def scene(self, name: str) -> tuple[DrawnScene, Camera, PlayerSlots]:
        row, table = self.rows[name], self.table(name)
        slots = occupied(row)
        labels = Scene.from_arrays(self.teacher.read(row, table)).to(self.device)
        camera = Camera(
            *(
                torch.as_tensor(table[k], dtype=torch.float32, device=self.device)
                for k in ("K", "R", "t")
            )
        )
        return DrawnScene.of(labels, slots), camera, slots

    def view(self, name: str, start: int = 0) -> tuple[Tensor, Camera, PlayerSlots]:
        scene, camera, slots = self.scene(name)
        part = scene.part(start, start + 64)
        return (
            camera.view(
                self.bodies.forward(part.pelvis, part.rotation, part.betas, part.scale)
            ),
            camera,
            slots,
        )

    # The items. Each of them can run alone.

    def environment(self) -> Row:
        def installed(name: str) -> str | None:
            try:
                return version(name)
            except PackageNotFoundError:
                return None

        names = ("nvdiffrast", "av", "opencv-python", "numpy", "smplx")
        return dict(
            cores=len(os.sched_getaffinity(0)),
            ram_available=ram_available(),
            torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name(0),
            gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
            packages={name: installed(name) for name in names},
            rows={
                k: dict(file=r["file"], frames=r["frames"])
                for k, r in self.rows.items()
            },
        )

    def film(self) -> Row:
        """The stored frames as training gets them: the pixels of the videos, and when."""
        frames = Frames(self.source, shared_feature_directory(FRAMES))
        rows = list(self.rows.values())
        film = Film(frames, rows, SharedDisk(), self.device)
        result: Row = dict(problems=[], ram_bytes=film.ram_bytes)
        for i, name in enumerate(self.rows):
            expected = self.frames(name)
            for mirrored in (False, True):
                before = dict(film.totals)
                start, cpu = time.perf_counter(), time.process_time()
                with closing(film(iter([Scheduled(i, mirrored)]))) as films:
                    found = next(films)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - start
                    cpu = time.process_time() - cpu
                    if not torch.equal(found.flip(2) if mirrored else found, expected):
                        result["problems"].append(f"{name}: {mirrored=} other pixels")
                result[f"{name}{'-mirrored' * mirrored}"] = dict(
                    frames=len(expected),
                    seconds=seconds,
                    cpu_seconds=cpu,
                    **{k: v - before[k] for k, v in film.totals.items()},
                    restore=measure(
                        partial(
                            restore,
                            film.slots[0][: len(expected)],
                            film.out[: len(expected)],
                        )
                    ),
                )
        return result

    def drawing(self) -> Row:
        """Both rasterizers at known pixels, and against each other on real people."""
        cuda = partial(CudaRasterizer, device=self.device)
        problems = [f"nvdiffrast: {p}" for p in known_pixels(cuda, self.device)]
        problems += [
            f"torch: {p}"
            for p in known_pixels(lambda f, _: TorchRasterizer(f), self.device)
        ]
        result: Row = dict(problems=problems)
        other = TorchRasterizer(self.bodies.faces)
        for name in self.rows:
            view, camera, _ = self.view(name)
            a, b = (r(view, inside(view), camera) for r in (self.nvdiffrast, other))
            drawn = int(((a > 0) | (b > 0)).sum())
            share = int((a != b).sum()) / max(drawn, 1)
            result[name] = dict(drawn_pixels=drawn, disagreement=share)
            if drawn == 0 or share > DISAGREEMENT:
                problems.append(f"{name}: the rasterizers disagree at {share:.3%}")
        return result

    def parts(self) -> Row:
        """64 frames at a time, as ``Redraw`` takes them."""
        result: Row = {}
        other = TorchRasterizer(self.bodies.faces)
        for name in ("middle", "longest"):
            scene, camera, slots = self.scene(name)
            now, view = scene.part(0, 64), self.view(name)[0]
            frames, drawn = self.frames(name)[:64], inside(view)
            owner = self.nvdiffrast(view, drawn, camera)

            def paint(
                frames: Tensor = frames,
                owner: Tensor = owner,
                slots: PlayerSlots = slots,
                ball: Tensor = now.ball,
                camera: Camera = camera,
            ) -> Tensor:
                return ring(mix(frames, owner, slots), ball, camera)

            result[name] = dict(
                frames=len(frames),
                players=sum(slots),
                vertices=measure(
                    partial(
                        self.bodies.forward,
                        now.pelvis,
                        now.rotation,
                        now.betas,
                        now.scale,
                    )
                ),
                nvdiffrast=measure(partial(self.nvdiffrast, view, drawn, camera)),
                torch=measure(partial(other, view, drawn, camera)),
                paint=measure(paint),
            )
        return result

    def encode(self) -> Row:
        """The clean video through ``Redraw`` gives the bytes that the extraction stores."""
        config, model = backbone("vjepab"), self.encoder
        result: Row = dict(problems=[])
        for name in ("shortest", "middle", "longest"):
            frames = self.frames(name)
            again = self.redraw.encode(frames)

            def window(i: int, j: int, frames: Tensor = frames) -> Tensor:
                return encoders.forward(config, model, frames[i:j])

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                stored, extra = encoders.encode_video(config, len(frames), window)
            same = torch.equal(stored, again.cpu())
            result[name] = dict(
                frames=len(frames),
                windows=len(extra["windows"]),
                equal=same,
                difference=None if same else differences(stored, again.cpu()),
                **measure(partial(self.redraw.encode, frames), repeats=2),
            )
            if not same:
                result["problems"].append(f"{name}: not the stored features")
        cost: float = result["longest"]["seconds"] / result["longest"]["windows"]

        def hours(rows: list[Row]) -> float:
            count = sum(len(encoders.video_windows(config, r["frames"])) for r in rows)
            return count * cost / 3600

        result["seconds_per_window"] = cost
        result["extraction_hours_without_decoding"] = dict(
            all_views=hours(self.source.rows), mirrored=hours(self.train)
        )
        result["mean_encode_seconds_of_a_training_view"] = (
            3600 * hours(self.train) / len(self.train)
        )
        return result

    def whole(self) -> Row:
        """One call as training and generation make it. The same input, the same bytes."""
        result: Row = dict(problems=[])
        for name in self.rows:
            scene, camera, slots = self.scene(name)
            frames = self.frames(name)
            before = frames.clone()
            first = self.redraw(scene, camera, frames, slots)
            second = self.redraw(scene, camera, frames, slots)
            if not torch.equal(first, second):
                result["problems"].append(f"{name}: two calls differ")
            if first.requires_grad or not torch.equal(frames, before):
                result["problems"].append(f"{name}: a gradient, or changed frames")
            del before, second
            # Impossible contacts change no pixel. Certain ones are the most to draw.
            draw = partial(self.redraw.draw, scene, camera, frames, slots)
            event = torch.ones(len(frames), 3, device=self.device)
            hitter = event.new_full((len(frames), sum(slots)), 1 / sum(slots))
            if not torch.equal(draw(), draw(Marks(event * 0, hitter * 0))):
                result["problems"].append(f"{name}: marks of impossible contacts")
            result[name] = dict(
                frames=len(frames),
                players=sum(slots),
                shape=list(first.shape),
                draw=measure(draw, 2),
                draw_with_marks=measure(partial(draw, Marks(event, hitter)), 2),
                total=measure(partial(self.redraw, scene, camera, frames, slots), 1),
            )
        return result

    def items(self) -> dict[str, Callable[[], Row]]:
        names = ("environment", "drawing", "parts", "encode", "whole", "film")
        return {name: getattr(self, name) for name in names}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("allmatch", "cache", "checkpoints", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--only", nargs="+", help="names of items")
    args = parser.parse_args()
    items = Bench(args.allmatch, args.cache, args.checkpoints).items()
    if args.only is not None:
        items = {name: items[name] for name in args.only}
    failed = run_items(items, args.output)
    if failed:
        sys.exit(f"Failed: {failed}")


if __name__ == "__main__":
    main()
