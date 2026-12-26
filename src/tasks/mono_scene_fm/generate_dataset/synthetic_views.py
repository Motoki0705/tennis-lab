"""E021 train-only contact schedules, detector residuals and calibrated renders."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from ..ball.audit import TEACHER
from ..ball.store import MANIFEST_SHA, BallStore
from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..training.data import read_teacher
from .dataset import publish
from .inputs import CAMERAS, IMAGE_SIZE, STEP, TIME_BASE, Arrays, court_rotation
from .synthetic import BOUNCE, NET, SHOT, STRIDE, Pattern, Rally, pattern, simulate

VERSION = "e021-synthetic-v1"
SOURCE = dict(inputs=INPUT_SHA, teacher=TEACHER, ball=MANIFEST_SHA)
Key = tuple[str, int, int, int]
Layout = tuple[list[Pattern], list[int]]


def train_views(
    data: Path, ball_dir: Path, teacher_dir: Path | None = None
) -> Iterator[tuple[Row, Arrays, np.ndarray, Arrays]]:
    source = VideoInputs(data)
    balls = BallStore(source, ball_dir)
    directory = (
        teacher_dir.resolve(strict=True)
        if teacher_dir is not None
        else source.inputs.parent / "teacher"
    )
    manifest = FileRef(directory / "manifest.json", TEACHER).read_json()
    targets = {r["file"]: r for r in manifest["examples"] if r["split"] == "train"}
    rows = [r for r in source.rows if r["split"] == "train"]
    ids = {r["clip"] for r in rows}
    if (
        len(ids) != 44
        or len(rows) != 176
        or {(r["clip"], r["camera"]) for r in rows}
        != {(c, v) for c in ids for v in CAMERAS}
        or manifest["status"] != "reviewed"
        or manifest["inputs_sha256"] != INPUT_SHA
    ):
        raise ValueError("Expected 44 reviewed train clips with all cameras")
    for row in rows:
        table = source.read(row)
        yield (
            row,
            table,
            balls.read(row, table).numpy(),
            read_teacher(directory, targets[row["file"]], row, table),
        )


def phases(n: int, frames: np.ndarray, kinds: np.ndarray) -> np.ndarray:
    """Classify offsets -6..-3, ±2 and 3..6, with the closest event taking priority."""
    result: np.ndarray = np.zeros(n, np.int32)
    distance = np.full(n, 7)
    for f, k in zip(frames, kinds, strict=True):
        delta: np.ndarray = np.arange(n) - int(np.floor(f + 0.5))
        use = np.abs(delta) < distance
        result[use] = k + np.where(delta[use] < -2, 4, np.where(delta[use] > 2, 8, 0))
        distance[use] = np.abs(delta[use])
    return result


def _keys(camera: str, near: int, phase: int, miss: int) -> tuple[Key, ...]:
    # Pool sparse strata in this fixed order. The last key retains camera + event.
    group = 0 if miss == 0 else 1 if miss <= 2 else 2 if miss <= 8 else 3
    return (
        (camera, near, phase, group),
        (camera, 2, phase, group),
        (camera, 2, phase, 4 + int(miss > 0)),
        (camera, 2, phase, 6),
    )


def jitter(camera: PinholeCamera, rng: np.random.Generator) -> PinholeCamera:
    center = camera.center + rng.uniform(-0.05, 0.05, 3)
    rotation = (
        Rotation.from_euler("xy", rng.uniform(-0.3, 0.3, 2), degrees=True).as_matrix()
        @ camera.rotation
    )
    k = camera.intrinsic.copy()
    k[:2, :2] *= rng.uniform(0.995, 1.005)
    return PinholeCamera(camera.camera_id, k, rotation, -rotation @ center)


def _inside(xy: np.ndarray) -> bool:
    return bool(-0.5 <= xy[0] < IMAGE_SIZE[0] and -0.5 <= xy[1] < IMAGE_SIZE[1])


@dataclass
class Detector:
    bank: dict[Key, list[tuple[np.ndarray, np.ndarray]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    off: dict[str, list[np.ndarray]] = field(default_factory=lambda: defaultdict(list))

    def observe(
        self,
        camera: PinholeCamera,
        xyz: np.ndarray,
        phase: np.ndarray,
        points: np.ndarray,
    ) -> None:
        uv, front = camera.project(xyz)
        if not front.all():
            raise ValueError("Teacher behind camera")
        missing = 0
        for x, u, k, p in zip(xyz, uv, phase, points, strict=True):
            item = (p.copy(), p[:2] - u)
            for key in _keys(camera.camera_id, int(x[1] < 0), int(k), missing):
                self.bank[key].append(item)
            missing = 0 if p[3] else missing + 1

    def draw(
        self,
        camera: PinholeCamera,
        xyz: np.ndarray,
        phase: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        uv, front = camera.project(xyz)
        if not front.all():
            raise ValueError("Synthetic trajectory behind camera")
        points: np.ndarray = np.zeros((len(xyz), 4), np.float32)
        missing = 0
        for i, (x, u, k) in enumerate(zip(xyz, uv, phase, strict=True)):
            for key in _keys(camera.camera_id, int(x[1] < 0), int(k), missing):
                options = self.bank[key]
                if len(options) >= 8:
                    break
            if not options:
                raise ValueError(f"No train observations for {key}")
            p, error = options[rng.integers(len(options))]
            if p[3]:
                q = u + error
                if not _inside(q) and np.linalg.norm(error) > 32:
                    q = u - error if _inside(u - error) else p[:2]
                if _inside(q):
                    points[i, :2] = q
                    points[i, 2:] = p[2:]
            missing = 0 if points[i, 3] else missing + 1
        return points

    def background(self, name: str, n: int, rng: np.random.Generator) -> np.ndarray:
        blocks = self.off[name]
        result: np.ndarray = np.zeros((n, 4), np.float32)
        i = 0
        while i < n:
            block = blocks[rng.integers(len(blocks))]
            length = min(n - i, len(block))
            j = rng.integers(len(block) - length + 1)
            result[i : i + length] = block[j : j + length]
            i += length
        return result


def fit(
    data: Path, ball_dir: Path
) -> tuple[list[Layout], dict[str, PinholeCamera], Detector]:
    detector = Detector()
    layouts = []
    cameras: dict[str, PinholeCamera] = {}
    for row, table, points, t in train_views(data, ball_dir):
        name = row["camera"]
        cam = PinholeCamera(name, table["K"], table["R"], table["t"])
        if not np.array_equal(cameras.setdefault(name, cam).matrix, cam.matrix):
            raise ValueError("Expected one fixed calibration per camera")
        events = t["event_frame"]
        valid = t["event_in_point"] & ~t["event_ignored_for_runs"]
        plans = []
        gaps = []
        last = 0
        for lo, hi in t["ball_intervals"]:
            a = int(np.searchsorted(table["frame"], lo))
            b = int(np.searchsorted(table["frame"], hi, side="right"))
            gaps.append(int(a - last))
            if a > last:
                detector.off[name].append(points[last:a])
            last = b
            use = valid & (events >= lo) & (events <= hi)
            kinds = t["event_kind"][use].tolist()
            plans.append(pattern(kinds, t["event_subtype"][use].tolist()))
            category = np.array(
                [{"shot": SHOT, "bounce": BOUNCE, "net": NET}[k] for k in kinds]
            )
            phase = phases(b - a, events[use] * STEP / (TIME_BASE // 30) - a, category)
            detector.observe(cam, t["ball_3d"][a:b], phase, points[a:b])
        if last < len(points):
            detector.off[name].append(points[last:])
        gaps.append(int(len(points) - last))
        if name == CAMERAS[0]:
            layouts.append((plans, gaps))
    return layouts, cameras, detector


def _clip(
    rallies: list[Rally],
    gaps: list[int],
    cameras: dict[str, PinholeCamera],
    detector: Detector,
    rng: np.random.Generator,
) -> tuple[Arrays, list[Row]]:
    runs = []
    pieces: list[np.ndarray] = []
    for r, gap in zip(rallies, gaps[:-1], strict=True):
        xyz, events = r.samples()
        pieces.append(np.zeros((gap, 3), np.float32))
        start = sum(len(x) for x in pieces)
        pieces.append(xyz)
        runs.append(
            dict(
                span=[start, start + len(xyz)],
                events=events.tolist(),
                underhand=r.plan.underhand,
                flights=r.plan.flights,
                rejects=dict(r.rejects),
            )
        )
    pieces.append(np.zeros((gaps[-1], 3), np.float32))
    raw = np.concatenate(pieces)
    weight: np.ndarray = np.zeros(len(raw), bool)
    calibration = []
    detections = []
    for name in CAMERAS:
        camera = jitter(cameras[name], rng)
        calibration.append(
            np.column_stack((camera.intrinsic, camera.rotation, camera.translation))
        )
        xyz = raw @ court_rotation(CAMERAS.index(name) >= 2).T
        points: list[np.ndarray] = []
        for run, gap in zip(runs, gaps[:-1], strict=True):
            a, b = run["span"]
            weight[a:b] = True
            steps, kinds = np.array(run["events"]).T
            phase = phases(b - a, steps / STRIDE, kinds)
            points.extend(
                (
                    detector.background(name, gap, rng),
                    detector.draw(camera, xyz[a:b], phase, rng),
                )
            )
        points.append(detector.background(name, gaps[-1], rng))
        detections.append(np.concatenate(points))
    return dict(
        xyz=raw,
        weight=weight,
        camera=np.array(calibration, np.float32),
        points=np.stack(detections),
    ), runs


def build(data: Path, ball_dir: Path, output: Path, count: int, seed: int = 42) -> Row:
    if count <= 0:
        raise ValueError("Positive interval count required")
    rng = np.random.default_rng(seed)
    layouts, cameras, detector = fit(data, ball_dir)
    # Complete shuffled blocks preserve the empirical frequencies of rare patterns.
    chosen = []
    remain = count
    while remain:
        for i in rng.permutation(len(layouts)):
            plans, gaps = layouts[i]
            if len(plans) <= remain:
                chosen.append((plans, gaps))
                remain -= len(plans)
    plans = [p for group, _ in chosen for p in group]
    with publish(output) as pending:
        rallies = []
        for i in range(0, count, 512):
            rallies.extend(simulate(plans[i : i + 512], rng))
        clips = []
        index = 0
        for i, (group, gaps) in enumerate(chosen):
            arrays, runs = _clip(
                rallies[index : index + len(group)], gaps, cameras, detector, rng
            )
            index += len(group)
            path = pending / f"clip_{i:05d}.npz"
            np.savez_compressed(path, **arrays)
            clips.append(dict(file=path.name, sha256=file_sha256(path), runs=runs))
        result = dict(
            version=VERSION, seed=seed, count=count, source=SOURCE, clips=clips
        )
        save_json(result, pending / "manifest.json")
    return result
