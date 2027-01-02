"""#4894 E006: the CNN features with and without V-JEPA, recomputed without the scorer, and the values it does not give.

    python -IB e006.py --dataset D --match G --scores O/evaluate/vjepa-ball --e003 X --e002 V --e006 N --audit A

N holds val-s42 and val-s43. ``--decision`` also compares the values with the saved outputs of the scorer.
"""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

OUTPUTS = {"A": "cnn", "B": "cnn-vjepa", "control": "cnn-vjepa-other-clip"}
SIDES = {name: tuple(f"{name}-{seed}" for seed in c.SEEDS) for name in ("e003", "e002", *OUTPUTS)}
DIFFERENCES = (("B", "A"), ("A", "e003"), ("B", "e003"), ("B", "control"), ("control", "A"))
RADII = (64, 20, 10)
COMPARISONS = {"a-vs-b": ("A", "B"), "e003-vs-a": ("e003", "A"), "e003-vs-b": ("e003", "B")}


def within(radius: float) -> c.Callable[[c.Array], float]:
    return lambda error: float((error <= radius).mean())


def rate(table: c.Table, side: str, radius: float, select: c.Select | None = None) -> c.Array:
    return c.mean_runs([table.rate(run, within(radius), select) for run in SIDES[side]])


def check_manifests(table: c.Table) -> None:
    """Both arms of a seed come from one checkpoint, on the CNN of the same E003 seed."""
    for name, output in OUTPUTS.items():
        for number, run in zip((42, 43), SIDES[name], strict=True):
            manifest, seed = table.detectors[run].manifest, table.detectors[run].manifest["settings"]["seed"]
            assert manifest["settings"]["output"] == output and seed["number"] == number
            assert manifest["checkpoint"] == table.detectors[f"A-s{number}"].manifest["checkpoint"]
            assert seed["cnn"]["sha256"] == table.detectors[f"e003-s{number}"].manifest["checkpoint"]["sha256"]
            assert not manifest["uncommitted_source"], run


def check_scorer(table: c.Table, decision: Path) -> None:
    check = c.Comparison()
    for name, (baseline, candidate) in COMPARISONS.items():
        saved = c.load(decision / f"{name}.json")["groups"]
        for group, select in c.groups(table.views).items():
            for metric, function in c.METRICS.items():
                a, b = (
                    c.mean_runs([table.rate(run, function, select) for run in SIDES[side]])
                    for side in (baseline, candidate)
                )
                check(f"{name} {group} {metric} baseline", a, saved[group]["baseline"][metric])
                check(f"{name} {group} {metric} candidate", b, saved[group]["candidate"][metric])
                check(f"{name} {group} {metric} difference", b - a, saved[group]["difference"][metric])
            found = [table.recovery([a], b, select) for a, b in product(SIDES[baseline], SIDES[candidate])]
            check(f"{name} {group} recovery", c.mean_runs(found), saved[group]["recovery"]["clip_mean"])
    check.report()


def check_audit(table: c.Table, points: c.Audit, decision: Path) -> None:
    """The points confirmed by eye, seed by seed. The scorer has no value within 10 px and no report of the control."""
    check = c.Comparison()
    for name, seed in product(("A", "B"), c.SEEDS):
        report = c.load(decision / f"{OUTPUTS[name]}-{seed}-report.json")["visual_audit"]["overall"]
        assert report["points"] == sum(len(frames) for frames, _ in points.values())
        for radius in (64, 20):
            mine = table.audited(f"{name}-{seed}", points, radius)
            check(f"audit {name}-{seed} {radius} px", mine, report["clip_mean"][f"within_{radius}px"])
    check.report()


def main() -> None:
    parser = c.arguments(__doc__)
    parser.add_argument("--e002", type=Path, required=True, help="outputs/ball_detection/vjepa")
    parser.add_argument("--e006", type=Path, required=True, help="outputs/ball_detection/vjepa-ball/e006")
    parser.add_argument("--audit", type=Path, required=True, help="run-i2741-meiji-ball-evidence/audit-reference")
    parser.add_argument("--decision", type=Path, help="directory of the saved comparisons of the scorer")
    args = parser.parse_args()
    views = c.load_views(args.dataset, args.match)
    roots = {
        **{f"e003-{s}": args.e003 / "val" / s for s in c.SEEDS}, **{f"e002-{s}": args.e002 / f"val-{s}" for s in c.SEEDS},
        **{f"{name}-{s}": args.e006 / f"val-{s}" / output for name, output in OUTPUTS.items() for s in c.SEEDS},
    }
    table = c.Table(views, {name: c.load_detector(root, views) for name, root in roots.items()})
    check_manifests(table)

    low = c.bootstrap(rate(table, "B", 64) - rate(table, "A", 64))[1]
    print("# decision: B - A within 64 px", c.show(rate(table, "B", 64) - rate(table, "A", 64)))
    print("V-JEPA helps" if low > 0 else "no effect confirmed under these conditions")
    print("\n# rates (%) and differences (points), mean of the seeds")
    for radius in RADII:
        print(f"{radius} px", {side: c.show(rate(table, side, radius)) for side in SIDES})
        print("     ", {f"{b} - {a}": c.show(rate(table, b, radius) - rate(table, a, radius)) for b, a in DIFFERENCES})
    print("B - e002", {f"{r} px": c.show(rate(table, "B", r) - rate(table, "e002", r)) for r in RADII})
    print("by seed, B - A within 64 px", {
        seed: c.show(table.rate(b, within(64)) - table.rate(a, within(64)))
        for seed, a, b in zip(c.SEEDS, SIDES["A"], SIDES["B"], strict=True)
    })
    print("by clip, B - A within 64 px", dict(zip(
        table.clips, (100 * (rate(table, "B", 64) - rate(table, "A", 64))).round(1).tolist(), strict=True
    )))
    print("\n# by group: A -> B, B - A")
    for group, select in c.groups(views).items():
        print(f"{group:20s}", " | ".join(
            f"{r} px {100 * np.nanmean(rate(table, 'A', r, select)):.1f} -> {100 * np.nanmean(rate(table, 'B', r, select)):.1f},"
            f" {c.show(rate(table, 'B', r, select) - rate(table, 'A', r, select))}" for r in RADII
        ))
    points = c.load_audit(args.audit, table)
    print("\n# points confirmed by eye:", sum(len(v[0]) for v in points.values()))
    for radius in RADII:
        value = {side: c.mean_runs([table.audited(run, points, radius) for run in runs]) for side, runs in SIDES.items()}
        print(f"{radius} px", {side: c.show(v) for side, v in value.items()}, "| B - A", c.show(value["B"] - value["A"]))
        print("     ", {f"{b} - {a}": c.show(value[b] - value[a]) for b, a in DIFFERENCES[1:]})
    print("\n# misses of e003 found by the same seed and by all pairs of seeds")
    for side in ("e002", *OUTPUTS):
        same = [table.recovery([a], b) for a, b in zip(SIDES["e003"], SIDES[side], strict=True)]
        every = [table.recovery([a], b) for a, b in product(SIDES["e003"], SIDES[side])]
        print(f"{side:8s}", c.show(c.mean_runs(same)), "|", c.show(c.mean_runs(every)))
    simple = c.mean_runs([table.higher_score(a, b) for a, b in product(SIDES["e003"], SIDES["e002"])])
    print("\n# reference: the higher score of e003 and e002, within 64 px", c.show(simple),
          "| B minus it", c.show(rate(table, "B", 64) - simple))
    if args.decision is not None:
        check_scorer(table, args.decision)
        check_audit(table, points, args.decision)


if __name__ == "__main__":
    main()
