"""#4894 E004: the E005 linear read test, split by clip and by the two frames of a tubelet. CPU only.

    read_test.py --data data points                      the 32 examples and their points, no features
    read_test.py --data data measure g-w64|l-w64|l-w32   one encoder, writes read/<condition>.json
    read_test.py --data data compare                     the agreed rules, writes read/comparison.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray

import conditions as c

E005 = c.REFERENCE / "e005-vjepa-probe.json"
E005_SHA = "5028ad71d53692211e61a0ebd9939fec5c11cb2a59881c0672c0848495f6d09e"
CONDITIONS = (c.CONTROL, *c.WINDOWS)
LABELS = ("pelvis", "ball")
KEYS = ("feature", "prior", "both")
GRIDS = {"native": False, "mean_2x2": True}
RADII = (16, 32, 64)
MARGIN = 0.05
Row: TypeAlias = dict[str, Any]
Floats: TypeAlias = NDArray[np.float64]


def second_frame(example: Any) -> Any:
    """Move only the teacher one frame later: 30 Hz index t+1 is read from the grid of (t, t+1).

    An odd last frame has its own image grid and no second frame, so that grid is dropped.
    """
    timed = ("player_position", "player_smpl_valid", "ball_3d", "ball_weight")
    teacher = {**example.teacher, **{k: example.teacher[k][1:] for k in timed}}
    features = None if example.features is None else example.features[: example.frames // 2]
    return replace(example, teacher=teacher, features=features)


def shifted(data: Any) -> Any:
    return replace(data, train=[second_frame(e) for e in data.train], val=[second_frame(e) for e in data.val])


@dataclass(frozen=True)
class Readout:
    average: bool
    scale: torch.Tensor
    weights: list[torch.Tensor]  # pelvis, ball
    prior: dict[str, Floats]
    train_hits: list[int]


def grid_features(example: Any, step: int, average: bool) -> torch.Tensor:
    x = example.features[:: step // 2].to(dtype=torch.float32)
    if average:
        x = x.reshape(len(x), 14, 2, 24, 2, -1).mean((2, 4))
    return x.flatten(1, 2)


def design(example: Any, step: int, average: bool, scale: torch.Tensor) -> torch.Tensor:
    x = grid_features(example, step, average) / scale
    return torch.cat([x, torch.ones_like(x[..., :1])], -1)


def fit(data: Any, average: bool) -> Readout:
    """evaluation/probe.py ``fit``, returning the coefficients. ``measure`` checks it against the original."""
    from src.tasks.mono_scene_fm.evaluation.probe import TRAIN_STEP, cell_ids, targets

    grid = (14, 24) if average else data.specs[0].grid
    scale = grid_features(data.train[0], TRAIN_STEP, average).flatten(0, 1).std(0).clamp_min(1e-3)
    d = scale.numel() + 1
    gram = torch.zeros((3, d, d), dtype=torch.float64)
    sums = gram.new_zeros((2, d))
    counts = [0, 0, 0]
    prior = {f"cam{i}": np.full((2, grid[0] * grid[1]), 0.001) for i in range(4)}
    for e in data.train:
        x = design(e, TRAIN_STEP, average, scale)
        for j, xy in enumerate(targets(e, TRAIN_STEP)):
            t, s = np.nonzero(np.isfinite(xy[..., 0]))
            ids = cell_ids(xy[t, s], grid)
            hit = x[t, ids].double()
            gram[j] += hit.T @ hit
            sums[j] += hit.sum(0)
            counts[j] += len(hit)
            np.add.at(prior[e.row["camera"]][j], ids, 1)
        background = x.flatten(0, 1)[::4]
        gram[2] += (background.T @ background).double()
        counts[2] += len(background)
    if not min(counts):
        raise ValueError("No positive patches for a training probe")
    weights = []
    for j in range(2):
        a = gram[j] / counts[j] + gram[2] / counts[2]
        a.diagonal().add_(0.001 * a.diagonal().mean())
        weights.append(torch.linalg.solve(a, sums[j] / counts[j]).float())
    return Readout(average, scale, weights, prior, counts[:2])


def point_errors(data: Any, readout: Readout) -> Row:
    """label -> predictor -> val example -> the errors in pixels of its points, in time order."""
    from src.tasks.mono_scene_fm.evaluation.probe import (
        VAL_STEP,
        errors,
        pixels,
        targets,
    )

    centers = pixels((14, 24) if readout.average else data.specs[0].grid)
    result: Row = {label: {key: {} for key in KEYS} for label in LABELS}
    for e in data.val:
        x = design(e, VAL_STEP, readout.average, readout.scale)
        for j, label in enumerate(LABELS):
            scores = (x @ readout.weights[j]).numpy()
            freq = np.log(readout.prior[e.row["camera"]][j])
            both = (scores - scores.mean()) / max(float(scores.std()), 1e-6) + 0.3 * (freq - freq.mean()) / max(
                float(freq.std()), 1e-6
            )
            points = targets(e, VAL_STEP)[j]
            for key, v in zip(KEYS, (scores, np.broadcast_to(freq, scores.shape), both), strict=True):
                result[label][key][e.name] = errors(v, points, centers)
    return result


def ball_times(data: Any) -> dict[str, list[int]]:
    """Teacher indices of the scored ball points, to prove that two encoders answered the same ones."""
    from src.tasks.mono_scene_fm.evaluation.probe import VAL_STEP, targets

    return {
        e.name: (np.flatnonzero(np.isfinite(targets(e, VAL_STEP)[1][:, 0, 0])) * VAL_STEP).tolist()
        for e in data.val
    }


def points_digest(data: Any) -> str:
    """The digest that ``probe`` computes before it reads any feature."""
    from src.tasks.mono_scene_fm.evaluation.probe import TRAIN_STEP, VAL_STEP, targets

    result = sha256()
    for split, step in ((data.train, TRAIN_STEP), (data.val, VAL_STEP)):
        for e in split:
            result.update(e.name.encode())
            for t in targets(e, step):
                result.update(t.astype("<f8").tobytes())
    return result.hexdigest()


def e005() -> Row:
    if c.digest(E005) != E005_SHA:
        raise ValueError(f"{E005} is not the E005 record")
    result: Row = json.loads(E005.read_bytes())
    return result


@contextmanager
def feature_root(name: str, keys: list[str]) -> Iterator[Path]:
    """The finished version, or for ViT-G a view of the examples whose transfer is already verified."""
    version = c.condition(name).spec.version
    parent = c.VITG_PARENT if name == c.CONTROL else c.FEATURES
    root, parts = parent / version, parent / f".{version}.parts"
    if root.exists() or name != c.CONTROL:
        missing = [k for k in keys if not (root / k / "meta.sha256").is_file()]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} of {len(keys)} examples missing in {root}: {missing}")
        yield root
        return
    missing = [k for k in keys if not (parts / k / "meta.sha256").is_file()]
    if missing:
        raise SystemExit(f"{name}: {len(missing)} of {len(keys)} examples not fetched yet: {missing}")
    with TemporaryDirectory(prefix="e004-") as scratch:
        view = Path(scratch) / version
        view.mkdir()
        # Every example repeats the version's identity. Its digest is compared with E005 after loading.
        meta = json.loads((parts / keys[0] / "meta.json").read_bytes())
        from src.utils.io import save_json

        save_json({k: meta[k] for k in ("schema_version", "identity", "input_manifest_sha256")}, view / "version.json")
        for key in keys:
            (view / key).symlink_to(parts / key, target_is_directory=True)
        yield view


def subset_keys(source: Any) -> list[str]:
    from src.tasks.mono_scene_fm.features.backbones import select_rows
    from src.tasks.mono_scene_fm.features.store import example_key

    return [example_key(r) for r in select_rows(source.rows, "subset")]


def teacher_only(source: Any, teacher: Path) -> Any:
    """The probe subset with features=None, for the point lists alone."""
    from src.tasks.mono_scene_fm.features.backbones import select_rows
    from src.tasks.mono_scene_fm.features.store import example_key
    from src.tasks.mono_scene_fm.training.data import Dataset, Example, read_teacher
    from src.tennis_scene.analytics.ingest.input_files import json_object

    labels = json_object((teacher / "manifest.json").read_bytes(), "teacher")
    records = {example_key(r): r for r in labels["examples"]}
    splits: dict[str, list[Any]] = {"train": [], "val": []}
    for row in select_rows(source.rows, "subset"):
        table = source.read(row)
        splits[row["split"]].append(
            Example(row, table, read_teacher(teacher, records[example_key(row)], row, table), None)
        )
    return Dataset(splits["train"], splits["val"], {})


def measure(name: str, data: Any) -> Row:
    """Both frames of the pair. The archived ``probe`` runs as well and must agree exactly."""
    from src.tasks.mono_scene_fm.evaluation.probe import probe, summarize

    result: Row = {}
    readouts: dict[str, Readout] = {}
    for frame, samples in (("first", data), ("second", shifted(data))):
        original = probe(samples, torch.device("cpu"))
        result[frame] = dict(points_sha256=original["points_sha256"], ball_times=ball_times(samples))
        for grid, average in GRIDS.items():
            readout = fit(samples, average)
            values = point_errors(samples, readout)
            for j, label in enumerate(LABELS):
                own = {k: summarize(list(itertools.chain(*values[label][k].values()))) for k in KEYS}
                if dict(train_hits=readout.train_hits[j], **own) != original[grid][label]:
                    raise RuntimeError(f"{name} {frame} {grid} {label}: differs from the archived probe")
            result[frame][grid] = dict(summary=original[grid], errors=values)
            if frame == "first":
                readouts[grid] = readout
            else:
                # Reference only: the second frame read with the coefficients of the first.
                carried = point_errors(samples, readouts[grid])
                result[frame][grid]["first_coefficients"] = dict(
                    summary={
                        label: {k: summarize(list(itertools.chain(*carried[label][k].values()))) for k in KEYS}
                        for label in LABELS
                    },
                    errors=carried,
                )
    return result


def reproduction(data: Any, result: Row) -> Row:
    """ViT-G against the stored E005 run: the same bytes, the same points, and the CPU-GPU difference."""
    stored = e005()
    keys = ("inputs_sha256", "teacher_sha256", "version_sha256", "feature_metadata_sha256")
    changed = [k for k in keys if data.identity[k] != stored["dataset"][k]]
    if changed:
        raise ValueError(f"The control does not use E005's files: {changed}")
    ((_, scores),) = stored["result"]["scores"].items()
    table = {}
    for grid, label, key in itertools.product(GRIDS, LABELS, KEYS):
        old, new = scores[grid][label][key], result["first"][grid]["summary"][label][key]
        table[f"{grid}/{label}/{key}"] = {k: [old[k], new[k]] for k in old}
    return dict(same_files=True, e005_and_here=table, exact=all(a == b for r in table.values() for a, b in r.values()))


def tally(errors: dict[str, list[float]], radius: float) -> dict[str, tuple[int, int]]:
    """Clip -> hits and points over its four cameras."""
    clips: dict[str, tuple[int, int]] = {}
    for name, values in errors.items():
        hits, n = clips.get(name.split("-")[0], (0, 0))
        clips[name.split("-")[0]] = (hits + sum(v <= radius for v in values), n + len(values))
    return clips


def interval(sides: list[dict[str, tuple[int, int]]]) -> Row:
    """Pooled rate, or the difference second minus first, with clips resampled as wholes.

    Four clips have only 4**4 = 256 ordered resamples, so all are enumerated instead of drawn.
    """
    clips = sorted(sides[0])
    if any(sorted(s) != clips for s in sides) or any(n == 0 for s in sides for _, n in s.values()):
        raise ValueError("Both sides need points in the same clips")
    draws = np.array(list(itertools.product(range(len(clips)), repeat=len(clips))))
    rates, resampled = [], []
    for side in sides:
        counts = np.array([side[k] for k in clips], dtype=np.float64)
        rates.append(counts[:, 0].sum() / counts[:, 1].sum())
        total = counts[draws].sum(1)
        resampled.append(total[:, 0] / total[:, 1])
    sign = (lambda x: x[1] - x[0]) if len(sides) == 2 else (lambda x: x[0])
    per_clip = {k: float(sign([s[k][0] / s[k][1] for s in sides])) for k in clips}
    bounds = [float(np.quantile(sign(resampled), q)) for q in (0.025, 0.975)]
    return dict(value=float(sign(rates)), ci95=bounds, clips=per_clip)


def within_margin(difference: float) -> bool:
    """At most five points worse. The slack only covers rounding when it is exactly five."""
    return difference >= -MARGIN - 1e-12


def compare() -> Row:
    reports = {name: json.loads((c.READ / f"{name}.json").read_bytes()) for name in CONDITIONS}
    for name, report in reports.items():
        c.check_identity(name, report["identity"])
        for frame in ("first", "second"):
            for field in ("points_sha256", "ball_times"):
                if report["result"][frame][field] != reports[c.CONTROL]["result"][frame][field]:
                    raise ValueError(f"{name}: {frame} {field} differs from the control")
        if report["result"]["first"]["points_sha256"] != c.POINTS_SHA:
            raise ValueError(f"{name}: not the E005 points")

    def ball(name: str, frame: str, grid: str, radius: int, carried: bool = False) -> dict[str, tuple[int, int]]:
        node = reports[name]["result"][frame][grid]
        return tally((node["first_coefficients"] if carried else node)["errors"]["ball"]["feature"], radius)

    result: Row = {"bootstrap": "all 256 clip resamples, pooled over points", "grids": {}}
    for grid in GRIDS:
        table: Row = {}
        for r in RADII:
            rates = {f"{n} {f}": interval([ball(n, f, grid, r)]) for n in CONDITIONS for f in ("first", "second")}
            rates |= {f"{n} second, first coefficients": interval([ball(n, "second", grid, r, True)]) for n in CONDITIONS}
            differences = {
                "l-w64 - g-w64": interval([ball("g-w64", "first", grid, r), ball("l-w64", "first", grid, r)]),
                "l-w32 - l-w64": interval([ball("l-w64", "first", grid, r), ball("l-w32", "first", grid, r)]),
                **{
                    f"{n}: second - first": interval([ball(n, "first", grid, r), ball(n, "second", grid, r)])
                    for n in CONDITIONS
                },
                **{
                    f"{n}: second (first coefficients) - first": interval(
                        [ball(n, "first", grid, r), ball(n, "second", grid, r, True)]
                    )
                    for n in CONDITIONS
                },
            }
            table[f"within_{r}px"] = dict(rates=rates, differences=differences)
        table["median_px"] = {
            f"{n} {f}": reports[n]["result"][f][grid]["summary"]["ball"]["feature"]["median_px"]
            for n in CONDITIONS
            for f in ("first", "second")
        }
        result["grids"][grid] = table
    # The agreed rules: the ball on the native grid, the first frame, within 32 px of the 768x448 image.
    main = result["grids"]["native"]["within_32px"]["differences"]
    encoder, window = main["l-w64 - g-w64"], main["l-w32 - l-w64"]
    result["rules"] = dict(
        margin=MARGIN,
        use_vitl=within_margin(encoder["value"]),
        use_32_frames=within_margin(window["value"]),
        # Whether the interval itself stays on one side of the margin. It does not change the rules.
        vitl_interval_decides=len({within_margin(x) for x in encoder["ci95"]}) == 1,
        window_interval_decides=len({within_margin(x) for x in window["ci95"]}) == 1,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("step", choices=["points", "measure", "compare"])
    parser.add_argument("condition", nargs="?", choices=CONDITIONS)
    args = parser.parse_args()
    if (args.step == "measure") != (args.condition is not None):
        parser.error("measure takes one condition")
    c.use_source()
    from src.tasks.mono_scene_fm.features.inputs import VideoInputs
    from src.tasks.mono_scene_fm.training.data import load_dataset
    from src.tennis_scene.analytics.ingest.input_files import json_object
    from src.utils.io import save_json

    if args.step == "compare":
        result = compare()
        path = save_json(result, c.READ / "comparison.json")
        native = result["grids"]["native"]
        print(json.dumps({"rules": result["rules"], "median_px": native["median_px"], **native["within_32px"]}, indent=1))
        print(path)
        return
    source = VideoInputs(args.data)
    teacher = (args.data / "mono_scene_fm/match001-v1/teacher").resolve(strict=True)
    if args.step == "points":
        data = teacher_only(source, teacher)
        report = {}
        for frame, samples in (("first", data), ("second", shifted(data))):
            times = ball_times(samples)
            counts = {k: n for k, (n, _) in tally({k: [0.0] * len(v) for k, v in times.items()}, 1).items()}
            report[frame] = dict(points_sha256=points_digest(samples), ball=sum(counts.values()), ball_by_clip=counts)
        print(json.dumps(report))
        if report["first"]["points_sha256"] != c.POINTS_SHA:
            raise SystemExit("Not the E005 points")
        return
    name = args.condition
    config = c.condition(name)
    with feature_root(name, subset_keys(source)) as root:
        identity = json_object((root / "version.json").read_bytes(), "version")["identity"]
        c.check_identity(name, identity)
        data = load_dataset(source, root, teacher, smoke=False, specs=(config.spec,), probe=True)
        result = measure(name, data)
    if result["first"]["points_sha256"] != c.POINTS_SHA:
        raise ValueError("Not the E005 points")
    report = dict(
        condition=name, identity=identity, dataset=data.identity, torch=str(torch.__version__),
        driver_sha256={p: c.digest(Path(__file__).with_name(p)) for p in ("conditions.py", "read_test.py")},
        result=result,
    )
    if name == c.CONTROL:
        report["reproduction"] = reproduction(data, result)
        print(json.dumps(report["reproduction"], indent=1))
    path = save_json(report, c.READ / f"{name}.json")
    for frame in ("first", "second"):
        print(name, frame, json.dumps(result[frame]["native"]["summary"]["ball"]["feature"]))
    print(path)


if __name__ == "__main__":
    main()
