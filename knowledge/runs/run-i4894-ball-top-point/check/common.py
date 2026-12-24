"""#4894: recompute the ball scores without importing the scorer (``src``). CPU only, reads only.

Inputs are the prediction files, the 30 Hz input table, the annotations and the 3D teacher.
The definitions come from src/tasks/ball_detection/evaluation/top_point/README.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np

Array: TypeAlias = Any
Key: TypeAlias = tuple[str, str]
Select: TypeAlias = Callable[[Key], Array]
Audit: TypeAlias = dict[Key, tuple[Array, Array]]  # rows of the 30 Hz axis and their positions
SEEDS = ("s42", "s43")
FOUND = 64.0
WRISTS = (9, 10)  # COCO left and right wrist
NATIVE, TABLE = np.array([1920.0, 1080.0]), np.array([768.0, 448.0])


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def arguments(description: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", type=Path, required=True, help="data/ball_detection/meiji")
    parser.add_argument("--match", type=Path, required=True, help="data/mono_scene_fm/match001-v1")
    parser.add_argument("--scores", type=Path, required=True, help="outputs/ball_detection/evaluate/vjepa-ball")
    parser.add_argument("--e003", type=Path, required=True, help="outputs/ball_detection/vjepa-ball/e003")
    return parser


@dataclass
class View:
    frame: Array  # source frames on the 30 Hz axis [N]
    observed: Array  # bool [N]
    xy: Array  # observed positions, 1920x1080 px [M, 2]
    velocity: Array  # px per source frame at the observed points; NaN without both neighbours
    half: Array  # near / far / unknown [M]
    wrist: Array  # px to the nearest visible wrist [M]
    people: Array  # visible player keypoints in px, NaN when hidden [N, 68, 2]


def _project(points: Array, table: Any) -> tuple[Array, Array]:
    """World points to source pixels. Pixel centres are integers in both images."""
    local = points @ table["R"].T + table["t"]
    image = local @ table["K"].T
    front = local[..., 2] > 0
    uv = image[..., :2] / np.where(front, image[..., 2], 1.0)[..., None]
    return (uv + 0.5) * NATIVE / TABLE - 0.5, front


def load_views(dataset: Path, match: Path) -> dict[Key, View]:
    """Every val view, checked against the hashes in the manifests. The test split is not opened."""
    rows = [r for r in load(match / "inputs/manifest.json")["examples"] if r["split"] == "val"]
    val = set(load(dataset / "splits.json")["val"])
    scenes = {(r["clip"], r["camera"]): r for r in load(match / "teacher/manifest.json")["examples"]}
    views = {}
    for row in rows:
        clip, camera = key = row["clip"], row["camera"]
        assert f"meiji/match_001/{clip}/{camera}" in val
        path, scene_path = match / "inputs" / row["file"], match / "teacher" / scenes[key]["file"]
        assert digest(path) == row["sha256"] and digest(scene_path) == scenes[key]["sha256"]
        with np.load(path) as data:
            table = {name: data[name] for name in ("frame", "K", "R", "t")}
        frame = table["frame"].astype(int)
        lines = (dataset / f"recordings/match_001/clips/{clip}/{camera}.jsonl").read_text().splitlines()
        points = [json.loads(line) for line in lines]
        assert [p["frame_index"] for p in points] == list(range(len(points)))
        points = [p["point"] for p in points]
        every = np.array([p["xy_native"] if p["xy_native"] else [np.nan] * 2 for p in points], float)
        observed = np.array([points[f]["kind"] == "observed" for f in frame])
        before, after = np.maximum(frame - 1, 0), np.minimum(frame + 1, len(points) - 1)
        velocity = (every[after] - every[before]) / (after - before)[:, None]
        with np.load(scene_path) as scene:
            assert np.array_equal(scene["frame"], frame)
            half = np.where(scene["ball_3d"][:, 1] < 0, "near", "far")
            half = np.where(scene["ball_weight"] > 0, half, "unknown")
            uv, front = _project(scene["player_kp_3d"], table)
            uv = np.where((scene["player_kp_3d_vis"] & front)[..., None], uv, np.nan)
        to_ball = np.linalg.norm(uv[:, :, WRISTS].reshape(len(frame), -1, 2) - every[frame][:, None], axis=-1)
        nearest = np.where(np.isnan(to_ball), np.inf, to_ball).min(axis=1)
        views[key] = View(
            frame, observed, every[frame][observed], velocity[observed], half[observed],
            nearest[observed], uv.reshape(len(frame), -1, 2),
        )
    assert len(views) == len(rows) == 44
    assert not any(name.split(".")[0] == "src" for name in sys.modules)
    return views


@dataclass
class Detector:
    """One prediction directory."""

    manifest: dict[str, Any]
    raw: dict[Key, dict[str, Array]]
    error: dict[Key, Array]  # px at the observed points; infinite without a candidate


def load_detector(root: Path, views: dict[Key, View]) -> Detector:
    manifest = load(root / "manifest.json")
    files = {(e["clip"], e["camera"]): e for e in manifest["examples"]}
    assert files.keys() == views.keys()
    assert len(manifest["examples"]) == len(list(root.glob("*.npz"))) == len(views)
    raw, error = {}, {}
    for key, view in views.items():
        path = root / files[key]["file"]
        assert digest(path) == files[key]["sha256"]
        with np.load(path) as data:
            raw[key] = {name: data[name] for name in data.files}
        assert np.array_equal(raw[key]["frame"], view.frame)
        distance = np.hypot(*(raw[key]["xy"][view.observed].astype(float) - view.xy).T)
        distance[~raw[key]["valid"][view.observed]] = np.inf
        error[key] = distance
    return Detector(manifest, raw, error)


def bootstrap(clips: Array) -> tuple[float, float, float]:
    """Mean over clips and its 95% interval: 10,000 resamplings of whole clips, seed 42."""
    clips = clips[~np.isnan(clips)]
    draws = np.random.default_rng(42).integers(len(clips), size=(10_000, len(clips)))
    interval = np.asarray(np.quantile(clips[draws].mean(axis=1), [0.025, 0.975]))
    return float(clips.mean()), float(interval[0]), float(interval[1])


def mean_runs(runs: Sequence[Array]) -> Array:
    """Average the seeds of each clip; a seed that is undefined in a clip is left out there."""
    table = np.array(runs)
    known = ~np.isnan(table)
    total = np.where(known, table, 0.0).sum(axis=0)
    return np.divide(total, known.sum(axis=0), out=np.full(table.shape[1], np.nan), where=known.any(axis=0))


@dataclass
class Table:
    """Per-clip values: views are averaged inside each clip."""

    views: dict[Key, View]
    detectors: dict[str, Detector]
    clips: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.clips = sorted({clip for clip, _ in self.views})

    def _clip_means(self, view_value: Callable[[Key], float | None]) -> Array:
        result = []
        for clip in self.clips:
            values = [view_value(key) for key in self.views if key[0] == clip]
            known = [v for v in values if v is not None]
            result.append(np.mean(known) if known else np.nan)
        return np.array(result)

    def rate(self, name: str, metric: Callable[[Array], float], select: Select | None = None) -> Array:
        def value(key: Key) -> float | None:
            error = self.detectors[name].error[key]
            error = error if select is None else error[select(key)]
            return float(metric(error)) if len(error) else None

        return self._clip_means(value)

    def recovery(self, missed: Sequence[str], found: str, select: Select | None = None) -> Array:
        """Share of the points missed by every detector in ``missed`` that ``found`` puts within 64 px."""

        def value(key: Key) -> float | None:
            lost = np.all([self.detectors[m].error[key] > FOUND for m in missed], axis=0)
            if select is not None:
                lost = lost & select(key)
            return float((self.detectors[found].error[key][lost] <= FOUND).mean()) if lost.any() else None

        return self._clip_means(value)

    def either(self, names: Sequence[str], radius: float = FOUND) -> Array:
        """Share of points that at least one of the detectors puts within the radius."""
        return self._clip_means(
            lambda key: float(np.any([self.detectors[n].error[key] <= radius for n in names], axis=0).mean())
        )

    def higher_score(self, first: str, second: str, radius: float = FOUND) -> Array:
        """Choose without the answer: keep the detector with the higher score. The scores are not calibrated."""

        def value(key: Key) -> float:
            use = self.views[key].observed
            keep = self.detectors[first].raw[key]["score"][use] >= self.detectors[second].raw[key]["score"][use]
            error = np.where(keep, self.detectors[first].error[key], self.detectors[second].error[key])
            return float((error <= radius).mean())

        return self._clip_means(value)

    def audited(self, name: str, points: Audit, radius: float) -> Array:
        """Rate at the points confirmed by eye, for the clips that have some."""
        rates: dict[str, list[float]] = {}
        for key, (frames, truth) in points.items():
            distance = np.hypot(*(self.detectors[name].raw[key]["xy"][frames] - truth).T)
            rates.setdefault(key[0], []).append(float((distance <= radius).mean()))
        return np.array([np.mean(rates[clip]) for clip in self.clips if clip in rates])

    def pooled(self, name: str) -> Array:
        return np.concatenate([self.detectors[name].error[key] for key in self.views])


def load_audit(directory: Path, table: Table) -> Audit:
    """The points confirmed by eye in #2741. Some were marked while looking at i935 candidates."""
    references = load(directory / "audit-reference-manifest.json")["references"]
    index: dict[Key, list[int]] = {}
    truth: dict[Key, list[list[float]]] = {}
    for clip in table.clips:
        entry = references[f"video_000/{clip}"]
        assert digest(directory / entry["path"]) == entry["sha256"]
        for row in load(directory / entry["path"])["rows"]:
            key = clip, row["camera_id"]
            if row["state"] == "visible" and row["frame_index"] in table.views[key].frame:
                index.setdefault(key, []).append(int(np.searchsorted(table.views[key].frame, row["frame_index"])))
                truth.setdefault(key, []).append(row["center_px"])
    return {key: (np.array(frames), np.array(truth[key])) for key, frames in index.items()}


METRICS: dict[str, Callable[[Array], float]] = {
    "within_64px": lambda e: float((e <= FOUND).mean()),
    "within_20px": lambda e: float((e <= 20).mean()),
    "median_px": lambda e: float(np.median(e)),
    "p90_px": lambda e: float(np.quantile(e, 0.9)),
}


def groups(views: dict[Key, View]) -> dict[str, Select | None]:
    def order(slot: int) -> Select:
        return lambda key: np.flatnonzero(views[key].observed) % 2 == slot

    def half(name: str) -> Select:
        return lambda key: views[key].half == name

    def camera(name: str) -> Select:
        return lambda key: np.full(len(views[key].half), key[1] == name)

    return {
        "overall": None,
        "pair/first": order(0),
        "pair/second": order(1),
        **{f"court_half/{name}": half(name) for name in ("far", "near", "unknown")},
        "wrist/near_wrist": lambda key: views[key].wrist <= 100,
        "wrist/flight": lambda key: views[key].wrist > 100,
        **{f"camera/cam{i}": camera(f"cam{i}") for i in range(4)},
    }


class Comparison:
    """Count the values compared with the scorer, and keep every mismatch."""

    def __init__(self) -> None:
        self.count, self.worst, self.mismatches = 0, 0.0, 0

    def __call__(self, label: str, mine: Array, theirs: dict[str, Any]) -> None:
        values, expected = bootstrap(mine), (theirs["value"], *theirs["ci95"])
        gap = max(abs(a - b) for a, b in zip(values, expected, strict=True))
        self.count, self.worst = self.count + len(values), max(self.worst, gap)
        if gap > 1e-9:
            self.mismatches += 1
            print("  MISMATCH", label, values, expected)

    def report(self) -> None:
        print(f"compared {self.count} values with the scorer: {self.mismatches} mismatches, max difference {self.worst:.1e}")
        if self.mismatches:
            raise SystemExit(1)


def show(clips: Array, scale: float = 100.0) -> str:
    value, low, high = (scale * v for v in bootstrap(clips))
    return f"{value:.1f} [{low:.1f}, {high:.1f}]"
