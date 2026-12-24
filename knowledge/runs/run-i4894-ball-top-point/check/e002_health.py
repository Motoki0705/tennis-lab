"""#4894 E002: checks that must hold whatever the score is: identities, training log, time, offset, collapse.

    python -IB e002_health.py --dataset D --match G --scores O/evaluate/vjepa-ball --e003 X --e002 V
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from e002 import VJEPA, X3D, detectors  # noqa: E402

FEATURES = "cd6c4f3c91d10ea9c70a61c788bade00cec28a85afcc15363414c568a729eebc"
COMMIT = "5ed183bf388406779c8f99d7b41cce75186a7b35"
SHOWN = ("i935", *X3D, *VJEPA)


def identities(root: Path, table: c.Table) -> None:
    views = table.views
    print("views", len(views), "frames", sum(len(v.frame) for v in views.values()), "observed", sum(len(v.xy) for v in views.values()))
    for seed in c.SEEDS:
        detector, fit = table.detectors[f"e002-{seed}"], root / f"fit-{seed}"
        manifest, summary, run = detector.manifest, c.load(fit / "summary.json"), c.load(fit / "run.json")
        settings, weights = manifest["settings"], c.digest(fit / "decoder.pt")
        assert weights == manifest["checkpoint"]["sha256"] == summary["weights"]["sha256"]
        assert settings["features_manifest_sha256"] == run["features"]["manifest_sha256"] == FEATURES
        assert manifest["commit"] == run["provenance"]["commit"] == COMMIT
        assert not manifest["uncommitted_source"] and not run["provenance"]["uncommitted_source"]
        assert run["config"]["seed"] == int(seed[1:]) and settings["score_threshold_applied"] is False
        raw = [detector.raw[key] for key in views]
        assert all(r["valid"].all() and np.isfinite(r["xy"]).all() and np.isfinite(r["score"]).all() for r in raw)
        low = sum(int((r["score"] < 0.5).sum()) for r in raw)
        print(f"{seed}: weights {weights[:12]} settings {settings}")
        print(f"    every frame has a finite point; {low} frames with score < 0.5 are kept; complete {summary['complete']}")


def training(root: Path) -> None:
    print("\n# training loss x1e-4, mean of 400 updates")
    for seed in c.SEEDS:
        rows = [c.json.loads(line) for line in (root / f"fit-{seed}/train.jsonl").read_text().splitlines()]
        assert [r["update"] for r in rows] == list(range(1, 3201))
        value = {name: np.array([r[name] for r in rows]) for name in rows[0]}
        assert all(np.isfinite(v).all() for v in value.values())
        loss, norm = value["loss"] * 1e4, value["gradient_norm"]
        print(seed, [round(float(part.mean()), 2) for part in loss.reshape(8, 400)], "first", round(float(loss[0]), 1),
              "| last 100", round(float(loss[-100:].mean()), 2), "| max after 400", round(float(loss[400:].max()), 1),
              "| gradient norm > 1:", int((norm > 1).sum()), "| updates without teacher", int((value["teacher_points"] == 0).sum()),
              "| lr max", float(value["learning_rate"].max()), "last", float(value["learning_rate"][-1]))


def shifted(table: c.Table) -> None:
    """Prediction of frame t+k scored against the teacher of frame t, on the points where every shift exists."""
    print("\n# prediction shifted by k frames at 30 Hz (k > 0: the prediction of a later frame)")
    for radius in (64, 20, 10):
        for name in SHOWN:
            row = []
            for shift in range(-2, 3):
                values = []
                for clip in table.clips:
                    per_view = []
                    for key, view in table.views.items():
                        if key[0] != clip:
                            continue
                        index = np.flatnonzero(view.observed)
                        use = (index >= 2) & (index < len(view.frame) - 2)
                        xy = table.detectors[name].raw[key]["xy"][index[use] + shift]
                        per_view.append((np.hypot(*(xy - view.xy[use]).T) <= radius).mean())
                    values.append(np.mean(per_view))
                row.append(round(100 * float(np.mean(values)), 1))
            print(f"{radius} px {name:9s}", dict(zip(range(-2, 3), row, strict=True)), "best at", int(np.argmax(row)) - 2)


def offsets(table: c.Table) -> None:
    print("\n# prediction - teacher, median px (x right, y down)")
    velocity = np.concatenate([v.velocity for v in table.views.values()])
    speed = np.hypot(*velocity.T)
    second = np.concatenate([np.flatnonzero(v.observed) % 2 == 1 for v in table.views.values()])
    camera = np.concatenate([[key[1]] * len(v.xy) for key, v in table.views.items()])
    for name in SHOWN:
        delta = np.concatenate([table.detectors[name].raw[k]["xy"][v.observed] - v.xy for k, v in table.views.items()])
        error = table.pooled(name)

        def median(use: c.Array, d: c.Array = delta) -> list[float]:
            return [round(float(v), 1) for v in np.median(d[use], axis=0)]

        hit, near = error <= 64, (error <= 20) & np.isfinite(speed)
        centred = delta[near] - np.median(delta[near], axis=0)
        lag = [
            float((velocity[near][part] * centred[part]).sum() / (velocity[near][part] ** 2).sum())
            for part in (np.ones(int(near.sum()), bool), ~second[near], second[near])
        ]
        print(f"{name:9s} within 64: {median(hit)} | within 20: {median(error <= 20)}, first {median((error <= 20) & ~second)},"
              f" second {median((error <= 20) & second)} | by camera", {str(cam): median((error <= 20) & (camera == cam)) for cam in np.unique(camera)})
        print("          lag in source frames (all, first, second):", [round(v, 3) for v in lag],
              "| median error of slow (< 3 px/frame) and fast (> 10) hits:",
              round(float(np.median(error[near & (speed < 3)])), 1), round(float(np.median(error[near & (speed > 10)])), 1))


def without_offset(table: c.Table) -> None:
    """How much of the 5 and 10 px rates is the constant offset of each run (median over the hits within 20 px)."""
    print("\n# rates after removing the constant offset, 5 / 10 / 20 px")
    for name in SHOWN:
        delta = {k: table.detectors[name].raw[k]["xy"][v.observed] - v.xy for k, v in table.views.items()}
        offset = np.median(np.concatenate(list(delta.values()))[table.pooled(name) <= 20], axis=0)

        def rate(move: c.Array, radius: int, d: dict[c.Key, c.Array] = delta) -> float:
            clips = [[(np.hypot(*(d[k] - move).T) <= radius).mean() for k in d if k[0] == clip] for clip in table.clips]
            return round(100 * float(np.mean([np.mean(views) for views in clips])), 1)

        print(f"{name:9s} offset {offset.round(1).tolist()} before", [rate(0 * offset, r) for r in (5, 10, 20)],
              "after", [rate(offset, r) for r in (5, 10, 20)])


def motion(table: c.Table) -> None:
    """Predicted step between two consecutive 30 Hz frames, regressed on the true step.

    1 is the true motion. 0 inside a pair would mean one answer for both of its frames.
    """
    print("\n# predicted motion / true motion between consecutive frames, both within 20 px")
    for name in SHOWN:
        steps: dict[bool, list[c.Array]] = {True: [], False: []}
        for key, view in table.views.items():
            index = np.flatnonzero(view.observed)
            xy, near = table.detectors[name].raw[key]["xy"][index], table.detectors[name].error[key] <= 20
            use = (np.diff(index) == 1) & near[1:] & near[:-1]
            pair = np.stack([np.diff(view.xy, axis=0), np.diff(xy, axis=0)], axis=1)
            for inside in steps:
                steps[inside].append(pair[use & ((index[:-1] % 2 == 0) == inside)])
        row = []
        for inside, label in ((True, "inside a pair"), (False, "between pairs")):
            true, predicted = np.concatenate(steps[inside]).transpose(1, 0, 2)
            row.append(f"{label} {(true * predicted).sum() / (true**2).sum():.3f} (n={len(true)})")
        print(f"{name:9s}", " | ".join(row))


def spread(table: c.Table) -> None:
    print("\n# where the points are; cells are 28 x 48, 'teacher' is the observed positions")
    cells = np.array([48, 28])

    def describe(points: c.Array, cameras: c.Array) -> str:
        cell = np.floor((points + 0.5) / c.NATIVE * cells).astype(int).clip(0, cells - 1)
        share = [Counter(map(tuple, cell[cameras == cam])).most_common(1)[0][1] / (cameras == cam).sum() for cam in sorted(set(cameras))]
        edge = ((points < 20) | (points > c.NATIVE - 21)).any(axis=1).mean()
        return f"cells used {len({(q, *p) for q, p in zip(cameras, map(tuple, cell), strict=True)})}, largest cell per camera {[f'{100 * s:.1f}%' for s in share]}, within 20 px of the border {100 * edge:.1f}%"

    cameras = np.concatenate([[key[1]] * len(v.xy) for key, v in table.views.items()])
    print("teacher  ", describe(np.concatenate([v.xy for v in table.views.values()]), cameras))
    for name in SHOWN:
        points = np.concatenate([table.detectors[name].raw[k]["xy"][v.observed] for k, v in table.views.items()])
        lost = table.pooled(name) > c.FOUND
        print(f"{name:9s}", describe(points, cameras))
        print("          misses only:", describe(points[lost], cameras[lost]))

    print("\n# misses: what the wrong point is close to, share within 100 px of a visible player keypoint")
    for name in ("teacher", *SHOWN):
        close, close_lost, steps, repeated = [], [], [], []
        for key, view in table.views.items():
            every = None if name == "teacher" else table.detectors[name].raw[key]["xy"]
            points = view.xy if every is None else every[view.observed]
            distance = np.linalg.norm(view.people[view.observed] - points[:, None], axis=-1)
            near = np.where(np.isnan(distance), np.inf, distance).min(axis=1) <= 100
            close.append(near)
            if every is not None:
                lost = table.detectors[name].error[key] > c.FOUND
                close_lost.append(near[lost])
                step = np.hypot(*np.diff(every, axis=0).T)
                steps.append(step > 200)
                repeated.append(step == 0)
        text = f"{name:9s} all points {100 * np.concatenate(close).mean():.1f}%"
        if close_lost:
            text += (f" | misses {100 * np.concatenate(close_lost).mean():.1f}% | frame-to-frame jumps over 200 px"
                     f" {100 * np.concatenate(steps).mean():.1f}% | identical to the previous frame {100 * np.concatenate(repeated).mean():.2f}%")
        print(text)

    print("\n# size of the misses, and agreement of the runs on them")
    for name in SHOWN:
        errors = table.pooled(name)
        lost = errors > c.FOUND
        bands = [int(((errors > a) & (errors <= b)).sum()) for a, b in ((64, 128), (128, 256), (256, 512), (512, np.inf))]
        print(f"{name:9s} misses {int(lost.sum())}, error 64-128/128-256/256-512/512+ px: {bands}")
    for a, b in ((X3D[0], X3D[1]), (VJEPA[0], VJEPA[1]), (X3D[0], VJEPA[0])):
        both = (table.pooled(a) > c.FOUND) & (table.pooled(b) > c.FOUND)
        first, second = (np.concatenate([table.detectors[n].raw[k]["xy"][v.observed] for k, v in table.views.items()]) for n in (a, b))
        same = np.hypot(*(first - second).T)[both] <= c.FOUND
        print(f"{a} and {b} both miss {int(both.sum())}, and answer within 64 px of each other: {100 * same.mean():.1f}%")


def main() -> None:
    parser = c.arguments(__doc__)
    parser.add_argument("--e002", type=Path, required=True, help="outputs/ball_detection/vjepa")
    args = parser.parse_args()
    views = c.load_views(args.dataset, args.match)
    table = c.Table(views, detectors(args, views))
    identities(args.e002, table)
    training(args.e002)
    shifted(table)
    offsets(table)
    without_offset(table)
    motion(table)
    spread(table)


if __name__ == "__main__":
    main()
