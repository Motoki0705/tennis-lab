"""One command from the estimates of all steps to the files of the page. CPU only.

``--data`` holds what the jobs and the study left, as they left it (links will do):

    tables/tables.json                                output of ``tables`` for E035
    steps.json                                        all numbers of the page
    estimates/main|geometry|halfway/<set>/<view>.npz  see ``read_estimates``
    pictures/<set>/<view>/step-04.mp4 (08, 12)        what the registered sampler drew

Only the chosen views need estimates and pictures. ``--list`` names them, and needs no
more than the tables.

The page shows the numbers of ``steps.json``. The estimates of the chosen views are scored
again, only to see that they belong to these numbers: every step has to give the errors
of its view. The tables are of another job, which made the registered generation too. Its
errors at the end may differ by ``steps.ACROSS``, and the page says by how much they do.

A missing or different file stops the build. ``--without`` leaves a generation or the
pictures out, and only when it is asked for. Data with the file ``TRIAL`` are made up:
they need ``--trial``, which writes that on the page, and nothing else takes them.

The page shows players. It must not go to the repository, Drive or a public place.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from base64 import b64encode
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any

import av
import numpy as np
import torch
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import FileRef, json_object
from src.utils.schema.court import (
    COURT_SKELETON,
    STANDARD_COURT_CONFIG,
    court_keypoints_3d,
)
from src.utils.schema.player import SMPLH_SKELETON

from ...allmatch.data import AllMatch
from ...allmatch.inputs import ADOPTED_SHA, AllMatchInputs, occupied
from ...evaluation.body import Body, Motion
from ...evaluation.metrics import PRIMARY, Metrics, score
from ...features.inputs import IMAGE_SIZE, Row, decode_video
from ...generate_dataset.dataset import publish
from ...models.state import Scene
from ...training.data import Example
from ..schedule import drawing_steps
from ..score import REGISTERED
from ..steps import ACROSS, LIMITS
from .choice import chosen
from .numbers import GENERATIONS, GEOMETRY, HALFWAY, Numbers
from .pack import millimetres, pack

HERE = Path(__file__).parent
STEPS = REGISTERED.steps
DRAWN = sorted(drawing_steps(STEPS, REGISTERED.drawings))
PICTURES = "pictures"
SAME_END = 1e-3  # m, between the estimate of the last step and the scene
FILE_LIMIT = 32 * 2**20  # of the server that shows the page
FILM_CRF, DRAWN_CRF = 25, 29
LOOKED_AT = 40  # times of each view and generation in the check of the projection


@dataclass(frozen=True)
class Estimates:
    """One view: the estimates of all steps, and at the end the scene itself."""

    steps: list[Scene]
    end: Scene


def read_estimates(path: Path, row: Row) -> Estimates:
    n, f = STEPS + 1, row["frames"]
    shapes = dict(
        ball_3d=(n, f, 3),
        player_position=(n, f, 4, 3),
        root_6d=(n, f, 4, 6),
        body_6d=(n, f, 4, 21, 6),
        smpl_betas=(n, 4, 10),
        scale=(n, 4),
    )
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    if arrays.keys() != shapes.keys() | {"s", "slots"}:
        raise ValueError(f"{path}: expected the six fields of all steps, s and slots")
    s, slots = arrays.pop("s"), arrays.pop("slots")
    if not np.allclose(s, np.arange(n) / STEPS) or slots.tolist() != [*occupied(row)]:
        raise ValueError(f"{path}: other steps, or players in other slots")
    for name, x in arrays.items():
        if x.shape != shapes[name] or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"{path}: invalid shape, dtype or values of {name}")
    for name in ("ball_3d", "player_position"):
        used = arrays[name] if name == "ball_3d" else arrays[name][:, :, slots]
        gap = np.abs(used[-1] - used[-2]).max()
        if gap > SAME_END:
            raise ValueError(f"{path}: {name} moves {gap:.4f} m after the last step")
    scenes = [
        Scene.from_arrays({name: x[i] for name, x in arrays.items()}) for i in range(n)
    ]
    return Estimates(scenes[:-1], scenes[-1])


def require_close(
    found: Metrics,
    expected: Metrics,
    what: str,
    limits: Mapping[str, float] = LIMITS,
) -> dict[str, float]:
    gaps = {}
    for key, limit in limits.items():
        a, b = found[key], expected[key]
        if (a is None) != (b is None):
            raise ValueError(f"{what}: {key} is there in one of the two only")
        gaps[key] = 0.0 if a is None or b is None else abs(a - b)
        if not gaps[key] <= limit:
            raise ValueError(f"{what}: {key} is {a}, and not {b}")
    return gaps


def points_of(motion: Motion, slots: Sequence[int]) -> NDArray[np.float32]:
    """[frame, point, xyz]: the ball, then the 22 joints of each player there is."""
    joints = (motion.relative + motion.pelvis[..., None, :])[:, slots]
    flat = joints.reshape(len(joints), -1, 3)
    result: NDArray[np.float32] = np.concatenate((motion.ball[:, None], flat), 1)
    return result


def encode(frames: Sequence[NDArray[np.uint8]], path: Path, crf: int) -> None:
    """For a browser that jumps to any time: short groups, and no reordered frames."""
    options = {"movflags": "+faststart"}
    with av.open(str(path), "w", options=options) as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width, stream.height = IMAGE_SIZE
        stream.pix_fmt = "yuv420p"
        stream.options = dict(crf=str(crf), preset="slow", g="15", bf="0")
        for frame in frames:
            picture = av.VideoFrame.from_ndarray(frame, format="rgb24")
            container.mux(stream.encode(picture))
        container.mux(stream.encode(None))


def read_pictures(path: Path, frames: int) -> list[NDArray[np.uint8]]:
    with av.open(str(path)) as container:
        found = [
            np.asarray(f.to_ndarray(format="rgb24"), np.uint8)
            for f in container.decode(video=0)
        ]
    if len(found) != frames or any(f.shape != (*IMAGE_SIZE[::-1], 3) for f in found):
        raise ValueError(f"{path}: expected {frames} frames of {IMAGE_SIZE}")
    return found


def seen(e: Example, points: NDArray[np.float32]) -> Row:
    """Where the scoring puts some of the points, for the check of the page."""
    times = np.unique(np.linspace(0, e.frames - 1, LOOKED_AT).astype(int))
    uv, front = e.camera().project(points[:, times])
    inside = front & ((uv >= 0) & (uv <= IMAGE_SIZE)).all(-1)
    uv = np.where(inside[..., None], uv, np.nan).astype(np.float32)
    return dict(times=times.tolist(), px=b64encode(uv.tobytes()).decode())


@dataclass(frozen=True)
class Builder:
    data: Path
    scenes: AllMatch
    media: Mapping[str, Path]  # by file name the original videos
    body: Body
    generations: Sequence[str]
    numbers: Numbers
    pictures: bool
    page: Path
    check: Path

    def generation(
        self, key: str, part: str, row: Row, e: Example, truth: Motion, name: str
    ) -> Row:
        file = row["file"]
        path = self.data / "estimates" / key / part / file
        found = read_estimates(path, row)
        slots = np.flatnonzero(occupied(row)).tolist()
        ordered, orders, gaps = [], [], []
        expected = self.numbers.errors(file, key)
        for i, scene in enumerate([*found.steps, found.end]):
            motion = self.body(scene)
            its = score(e, truth, motion)
            what = f"{file}, {key}, " + (f"step {i + 1}" if i < STEPS else "the end")
            gaps.append(require_close(its["metrics"], expected[i], what))
            if i < STEPS:
                ordered.append(points_of(motion.ordered(its["order"]), slots))
                orders.append(its["order"])
        points = np.stack(ordered)
        write(self.page / name / f"{key}.json", pack(points))
        write(self.check / f"{name.replace('/', '-')}-{key}.json", seen(e, points))
        rounding = np.abs(points.astype(np.float64) - millimetres(points) / 1000).max()
        return dict(
            # Steps that give the two players of a side the other way round.
            reordered=[i + 1 for i in range(STEPS) if orders[i] != orders[-1]],
            rounding_mm=float(rounding * 1000),
            largest_gap={k: max(g[k] for g in gaps) for k in LIMITS},
        )

    def films(self, part: str, row: Row, e: Example, folder: Path) -> None:
        original = FileRef(self.media[row["file"]], row["media_sha256"]).verify()
        encode(
            list(decode_video(original, row, e.table)), folder / "film.mp4", FILM_CRF
        )
        if self.pictures:
            where = self.data / PICTURES / part / e.name
            for step in DRAWN:
                frames = read_pictures(where / f"step-{step:02d}.mp4", e.frames)
                encode(frames, folder / f"drawn-{step:02d}.mp4", DRAWN_CRF)

    def view(self, part: str, row: Row, why: Row, number: int) -> Row:
        table = self.scenes.source.read(row)
        labels = self.scenes.teacher.read(row, table)
        e = Example(row, table, labels, (), player_slots=occupied(row))
        truth = self.body(e.target())
        slots = np.flatnonzero(occupied(row)).tolist()
        short = f"{part.removeprefix('match_')}-{number}"
        name = f"views/{short}"
        (self.page / name).mkdir(parents=True)
        found = {
            key: self.generation(key, part, row, e, truth, name)
            for key in self.generations
        }
        valid = labels["player_smpl_valid"][:, slots]
        write(
            self.page / name / "truth.json",
            dict(
                pack(points_of(truth, slots)[None]),
                ball=marks(labels["ball_weight"] > 0),
                players=[marks(own) for own in valid.T],
            ),
        )
        self.films(part, row, e, self.page / name)
        camera = {k: np.asarray(table[k], np.float64).tolist() for k in ("K", "R")}
        return dict(
            id=short,
            set=part,
            name=e.name,
            frames=e.frames,
            slots=slots,
            why=why,
            camera=camera | dict(t=np.ravel(table["t"]).astype(float).tolist()),
            generations=found,
        )


def marks(flags: np.ndarray) -> str:
    return "".join("1" if flag else "0" for flag in flags)


def write(path: Path, value: Any) -> None:
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path.write_text(text)


def require_tables(numbers: Numbers, tables: Row, parts: Iterable[str]) -> Row:
    """By how much the means of the registered generation at the end differ from those in
    the tables of E035, by set. They are of two jobs."""
    found = {}
    for part in parts:
        scores = tables["sets"][part]["scores"][tables["main"]]
        expected = {k: scores[k]["mean"] for k in PRIMARY}
        what = f"{part}, mean at the end"
        gaps = found[part] = require_close(numbers.end(part), expected, what, ACROSS)
        text = ", ".join(f"{k} {v:.2g}" for k, v in gaps.items())
        print(f"{part}: the tables and the numbers differ by {text}")
    return found


def report(page: Path, views: Sequence[Row]) -> None:
    for view in views:
        own = view["generations"]
        gaps = {k: max(g["largest_gap"][k] for g in own.values()) for k in LIMITS}
        print(
            f"{view['id']} {view['name']}: {view['frames']} times, scored again within "
            + ", ".join(f"{k} {v:.2g}" for k, v in gaps.items())
            + f", rounded by {max(g['rounding_mm'] for g in own.values()):.2f} mm"
        )
    files = [p for p in sorted(page.rglob("*")) if p.is_file()]
    for path in files:
        size = path.stat().st_size
        print(f"{size / 1e6:8.2f} MB  {path.relative_to(page)}")
        if size > FILE_LIMIT:
            raise ValueError(f"{path.name}: more than {FILE_LIMIT / 2**20:.0f} MiB")
    total = sum(p.stat().st_size for p in files)
    print(f"{total / 1e6:8.2f} MB  in {len(files)} files")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--list", action="store_true", help="the chosen views, and stop"
    )
    parser.add_argument("--without", nargs="+", choices=(HALFWAY, PICTURES), default=[])
    parser.add_argument("--trial", action="store_true", help="the data are made up")
    parser.add_argument("--root", type=Path, help="the versions, with the teacher")
    parser.add_argument("--inputs", type=Path, help="if they are not under ROOT")
    parser.add_argument(
        "--adopted", type=Path, help="manifest with the original videos"
    )
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    tables = json_object((args.data / "tables/tables.json").read_bytes(), "tables")
    if not args.trial == (args.data / "TRIAL").exists() == tables["smoke"]:
        raise ValueError("Made-up data and --trial belong together")
    views = {
        part: chosen(own["shown"])
        for part, own in tables["sets"].items()
        if "shown" in own
    }
    keys = [key for key in GENERATIONS if key not in args.without]
    if args.list:
        for part, own in views.items():
            for file in own:
                for key in keys:
                    print(f"estimates/{key}/{part}/{file}")
                if PICTURES not in args.without:
                    for step in DRAWN:
                        name = file.removesuffix(".npz")
                        print(f"{PICTURES}/{part}/{name}/step-{step:02d}.mp4")
        return
    if None in (args.root, args.adopted, args.output):
        parser.error("all but --list need ROOT, ADOPTED and OUTPUT")
    torch.set_num_threads(1)
    scenes = AllMatch(args.root, AllMatchInputs(args.inputs or args.root / "inputs"))
    scored = scenes.scored_rows()
    numbers = Numbers(args.data / "steps.json", STEPS, DRAWN)
    numbers.require_all(keys, scored)
    apart = require_tables(numbers, tables, scored)
    adopted = FileRef(args.adopted, ADOPTED_SHA).read_json()["examples"]
    body, _ = Body.load(args.ckpt, torch.device("cpu"))
    court = court_keypoints_3d(STANDARD_COURT_CONFIG).numpy().round(3)
    with (
        publish(args.output) as page,
        TemporaryDirectory(dir=args.output.parent) as check,
    ):
        builder = Builder(
            args.data,
            scenes,
            {r["file"]: Path(r["media"]) for r in adopted},
            body,
            keys,
            numbers,
            PICTURES not in args.without,
            page,
            Path(check),
        )
        found = []
        for part, own in views.items():
            rows = {r["file"]: r for r in scored[part]}
            for number, (file, why) in enumerate(own.items(), 1):
                found.append(builder.view(part, rows[file], why, number))
                print("made", file, flush=True)
        write(
            page / "data.json",
            dict(
                trial=args.trial,
                steps=STEPS,
                drawn=DRAWN if builder.pictures else [],
                read=[step + 1 for step in DRAWN],
                reads={
                    k: [] if k == GEOMETRY else [s + 1 for s in DRAWN] for k in keys
                },
                generations=keys,
                skeleton=SMPLH_SKELETON,
                court=[
                    [court[a].tolist(), court[b].tolist()] for a, b in COURT_SKELETON
                ],
                views=found,
            ),
        )
        files = {view["id"]: f"{view['name']}.npz" for view in found}
        write(page / "numbers.json", numbers.of_page(keys, files) | dict(apart=apart))
        for path in sorted((HERE / "static").iterdir()):
            copyfile(path, page / path.name)
        subprocess.run(["node", HERE / "check.mjs", page, check], check=True)
        report(page, found)
        if numbers.missing:
            print("NOT IN steps.json, and named on the page:", *numbers.missing)


if __name__ == "__main__":
    main()
