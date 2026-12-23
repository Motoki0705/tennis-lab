"""#4894 E002: independent recomputation of the final decision, and the exploratory tables of E002.md.

    python -IB e002.py --dataset D --match G --scores O/evaluate/vjepa-ball --e003 X --e002 V --audit A
"""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

X3D, VJEPA = ("e003-s42", "e003-s43"), ("e002-s42", "e002-s43")
BASELINES = {"e003": X3D, "x3d": ("x3d",), "i935": ("i935",)}


def detectors(args: c.argparse.Namespace, views: dict[c.Key, c.View]) -> dict[str, c.Detector]:
    roots = {
        "i935": args.scores / "e001/i935", "x3d": args.scores / "e001/x3d-dpt",
        "prior": args.scores / "e001/position-prior",
        **{f"e003-{s}": args.e003 / "val" / s for s in c.SEEDS},
        **{f"e002-{s}": args.e002 / f"val-{s}" for s in c.SEEDS},
    }
    return {name: c.load_detector(root, views) for name, root in roots.items()}


def check_comparison(
    table: c.Table, path: Path, baseline: tuple[str, ...], candidate: tuple[str, ...], reference: str,
    joint: bool, check: c.Comparison,
) -> None:
    saved = c.load(path)["groups"]
    selections = c.groups(table.views)
    assert saved.keys() == selections.keys()
    for group, select in selections.items():
        row, label = saved[group], f"{path.stem} {group}"
        for metric, function in c.METRICS.items():
            a, b = (c.mean_runs([table.rate(run, function, select) for run in side]) for side in (baseline, candidate))
            check(f"{label} {metric} baseline", a, row["baseline"][metric])
            check(f"{label} {metric} candidate", b, row["candidate"][metric])
            check(f"{label} {metric} difference", b - a, row["difference"][metric])
        for also, part in (((), row), (("i935",), row.get("joint_misses"))):
            if also and not joint:
                assert part is None
                continue
            found = c.mean_runs([table.recovery([a, *also], b, select) for a, b in product(baseline, candidate)])
            other = c.mean_runs([table.recovery([a, *also], reference, select) for a in baseline])
            check(f"{label} recovery {also}", found, part["recovery"]["clip_mean"])
            check(f"{label} reference {also}", other, part["reference_recovery"]["clip_mean"])
            check(f"{label} minus reference {also}", found - other, part["recovery_minus_reference"])


def check_scorer(table: c.Table, decision: Path) -> None:
    check = c.Comparison()
    for name, baseline in BASELINES.items():
        check_comparison(table, decision / f"{name}-vs-e002.json", baseline, VJEPA, "prior", name != "i935", check)
        if name != "i935":
            check_comparison(table, decision / f"{name}-vs-e002-against-i935.json", baseline, VJEPA, "i935", False, check)
    for a, b in product(c.SEEDS, c.SEEDS):
        path = decision / f"seed-e003-{a}-vs-e002-{b}.json"
        check_comparison(table, path, (f"e003-{a}",), (f"e002-{b}",), "prior", True, check)
    for seed in c.SEEDS:
        report = c.load(decision / f"e002-{seed}-report.json")["overall"]
        assert report["no_candidate"] == 0
        for metric, function in c.METRICS.items():
            check(f"report {seed} {metric}", table.rate(f"e002-{seed}", function), report["clip_mean"][metric])
    check.report()


def radii(table: c.Table) -> None:
    print("\n# rates by radius, mean of the seeds")
    for radius in (5, 10, 15, 20, 32, 64, 128):
        def rate(name: str, r: int = radius) -> c.Array:
            return table.rate(name, lambda e: float((e <= r).mean()))

        after, vjepa = (c.mean_runs([rate(n) for n in side]) for side in (X3D, VJEPA))
        print(f"{radius:3d} px", {n: c.show(rate(n)) for n in ("i935", "x3d", *X3D, *VJEPA)})
        print("       e003", c.show(after), "| e002", c.show(vjepa), "| e002-e003", c.show(vjepa - after),
              "| e002-i935", c.show(vjepa - rate("i935")), "| e002-x3d", c.show(vjepa - rate("x3d")))
    medians = {n: table.rate(n, c.METRICS["median_px"]) for n in ("i935", "x3d", *X3D, *VJEPA)}
    print("median px", {n: c.show(v, 1) for n, v in medians.items()})


def combinations(table: c.Table) -> None:
    """The ceiling of choosing between two detectors with the answer in hand."""
    print("\n# at least one of the detectors within the radius")
    best = c.mean_runs([table.rate(n, c.METRICS["within_64px"]) for n in X3D])
    pairs = {
        "e003 + e002": list(product(X3D, VJEPA)),
        "e003 + i935": [(a, "i935") for a in X3D],
        "e003 + x3d before": [(a, "x3d") for a in X3D],
        "e003 + prior": [(a, "prior") for a in X3D],
        "e003 s42 + s43": [X3D],
        "e002 s42 + s43": [VJEPA],
        "e002 + i935": [(b, "i935") for b in VJEPA],
        "e003 + e002 + i935": [(a, b, "i935") for a, b in product(X3D, VJEPA)],
        "e003 s42 + s43 + i935": [(*X3D, "i935")],
        "e003 s42 + s43 + e002": [(*X3D, b) for b in VJEPA],
    }
    values = {}
    for name, runs in pairs.items():
        values[name] = c.mean_runs([table.either(run) for run in runs])
        close = c.mean_runs([table.either(run, 20) for run in runs])
        print(f"{name:24s} 64 px {c.show(values[name])} | over e003 {c.show(values[name] - best)} | 20 px {c.show(close)}")
    for other in ("e003 + i935", "e003 s42 + s43"):
        print(f"e003 + e002 minus {other}:", c.show(values["e003 + e002"] - values[other]))
    print("\n# share of the misses found by another run")
    for missed, found in (*[(a, b) for a in X3D for b in X3D if a != b], *[(a, b) for a in VJEPA for b in VJEPA if a != b]):
        print(f"{missed} missed, {found} found", c.show(table.recovery([missed], found)))
    print("e003 missed, x3d before found", c.show(c.mean_runs([table.recovery([a], "x3d") for a in X3D])))
    print("both e003 seeds missed, e002 found", c.show(c.mean_runs([table.recovery(X3D, b) for b in VJEPA])))
    print("both e003 seeds missed, i935 found", c.show(table.recovery(X3D, "i935")))
    print("e003, x3d before and i935 missed, e002 found",
          c.show(c.mean_runs([table.recovery([a, "x3d", "i935"], b) for a, b in product(X3D, VJEPA)])))
    for label, side in {"i935": ("i935",), "x3d before": ("x3d",), "e003": X3D}.items():
        print(f"e002 missed, {label} found", c.show(c.mean_runs([table.recovery([b], a) for a, b in product(side, VJEPA)])))


def higher_score(table: c.Table) -> None:
    """Choosing without the answer: keep the detector with the higher score. The scores are not calibrated."""
    def rate(a: str, b: str) -> c.Array:
        def value(key: c.Key) -> float:
            use = table.views[key].observed
            first = table.detectors[a].raw[key]["score"][use] >= table.detectors[b].raw[key]["score"][use]
            error = np.where(first, table.detectors[a].error[key], table.detectors[b].error[key])
            return float((error <= c.FOUND).mean())

        return table._clip_means(value)

    best = c.mean_runs([table.rate(n, c.METRICS["within_64px"]) for n in X3D])
    print("\n# higher score wins")
    for name, runs in {
        "e003 + e002": list(product(X3D, VJEPA)), "e003 + i935": [(a, "i935") for a in X3D], "e003 s42 + s43": [X3D],
    }.items():
        chosen = c.mean_runs([rate(a, b) for a, b in runs])
        print(f"{name:16s} 64 px {c.show(chosen)} | over e003 {c.show(chosen - best)}")


def audited(table: c.Table, audit: Path, decision: Path) -> None:
    """The points confirmed by eye in #2741. Some were marked while looking at i935 candidates."""
    references = c.load(audit / "audit-reference-manifest.json")["references"]
    index: dict[c.Key, list[int]] = {}
    truth: dict[c.Key, list[list[float]]] = {}
    for clip in table.clips:
        entry = references[f"video_000/{clip}"]
        assert c.digest(audit / entry["path"]) == entry["sha256"]
        for row in c.load(audit / entry["path"])["rows"]:
            key = clip, row["camera_id"]
            if row["state"] == "visible" and row["frame_index"] in table.views[key].frame:
                index.setdefault(key, []).append(int(np.searchsorted(table.views[key].frame, row["frame_index"])))
                truth.setdefault(key, []).append(row["center_px"])
    print("\n# points confirmed by eye:", sum(map(len, index.values())), "in", len({k[0] for k in index}), "clips")
    check = c.Comparison()
    for radius, metric in ((64, "within_64px"), (20, "within_20px")):
        value = {}
        for name, detector in table.detectors.items():
            rates: dict[str, list[float]] = {}
            for key, frames in index.items():
                distance = np.hypot(*(detector.raw[key]["xy"][frames] - np.array(truth[key])).T)
                rates.setdefault(key[0], []).append(float((distance <= radius).mean()))
            value[name] = np.array([np.mean(rates[clip]) for clip in table.clips if clip in rates])
            if name[:3] == "e00":
                report = c.load(decision / f"{name}-report.json")["visual_audit"]["overall"]
                check(f"audit {name} {metric}", value[name], report["clip_mean"][metric])
        after, vjepa = (c.mean_runs([value[n] for n in side]) for side in (X3D, VJEPA))
        print(f"{radius} px", {n: c.show(v) for n, v in value.items() if n != "prior"})
        print("      e003", c.show(after), "| e002", c.show(vjepa), "| e002-e003", c.show(vjepa - after),
              "| e002-i935", c.show(vjepa - value["i935"]), "| by clip", (100 * (vjepa - after)).round(0).tolist())
    check.report()


def details(table: c.Table) -> None:
    print("\n# by group: e003, e002, difference, and misses of e003 found by e002 / i935")
    for group, select in c.groups(table.views).items():
        rows = []
        for radius in (64, 20, 10):
            def rate(name: str, r: int = radius, s: c.Select | None = select) -> c.Array:
                return table.rate(name, lambda e: float((e <= r).mean()), s)

            a, b = (c.mean_runs([rate(n) for n in side]) for side in (X3D, VJEPA))
            rows.append(f"{radius} px {100 * a.mean():.1f} -> {100 * b.mean():.1f}, {c.show(b - a)}")
        print(f"{group:20s}", " | ".join(rows))
    print("\n# second frame of the pair minus the first")
    halves = c.groups(table.views)
    for name, side in {"i935": ("i935",), "x3d": ("x3d",), "e003": X3D, "e002": VJEPA, **{n: (n,) for n in VJEPA}}.items():
        row = []
        for radius in (64, 20, 10, 5):
            def rate(n: str, slot: str, r: int = radius) -> c.Array:
                return table.rate(n, lambda e: float((e <= r).mean()), halves[f"pair/{slot}"])

            row.append(f"{radius} px {c.show(c.mean_runs([rate(n, 'second') - rate(n, 'first') for n in side]))}")
        print(f"{name:9s}", " | ".join(row))
    print("\n# by clip and view, 64 px")
    for clip, *values in zip(table.clips, *(c.mean_runs([table.rate(n, c.METRICS["within_64px"]) for n in side]) for side in (X3D, VJEPA)), strict=True):
        print(clip, [f"{100 * v:.1f}" for v in values], f"{100 * (values[1] - values[0]):+.1f}")
    gaps = {}
    for key in table.views:
        a, b = (np.mean([(table.detectors[n].error[key] <= c.FOUND).mean() for n in side]) for side in (X3D, VJEPA))
        gaps[key] = (b - a, a, b, len(table.views[key].xy))
    ranked = sorted(gaps.items(), key=lambda item: item[1][0])
    print("views where e002 is higher", sum(g[0] > 0 for g in gaps.values()), "lower", sum(g[0] < 0 for g in gaps.values()))
    for (clip, camera), (gap, a, b, points) in (*ranked[:4], *ranked[-4:]):
        print(f"  {clip}/{camera} n={points} {100 * a:.1f} -> {100 * b:.1f} ({100 * gap:+.1f})")
    lost = {n: table.pooled(n) > c.FOUND for n in table.detectors}
    print("points over 64 px", {n: int(v.sum()) for n, v in lost.items()})
    print("missed by both seeds: e003", int((lost[X3D[0]] & lost[X3D[1]]).sum()), "e002", int((lost[VJEPA[0]] & lost[VJEPA[1]]).sum()))
    everything = np.all([lost[n] for n in ("i935", *X3D, *VJEPA)], axis=0)
    print("missed by i935, both e003 and both e002:", int(everything.sum()))


def main() -> None:
    parser = c.arguments(__doc__)
    parser.add_argument("--e002", type=Path, required=True, help="outputs/ball_detection/vjepa")
    parser.add_argument("--audit", type=Path, required=True, help="run-i2741-meiji-ball-evidence/audit-reference")
    args = parser.parse_args()
    views = c.load_views(args.dataset, args.match)
    table = c.Table(views, detectors(args, views))
    check_scorer(table, args.scores / "decision")
    radii(table)
    combinations(table)
    higher_score(table)
    audited(table, args.audit, args.scores / "decision")
    details(table)


if __name__ == "__main__":
    main()
