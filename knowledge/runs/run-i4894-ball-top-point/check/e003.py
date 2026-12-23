"""#4894 E003: independent recomputation of the saved comparisons, and what the trajectory gate left in place.

    python -IB e003.py --dataset D --match G --scores O/evaluate/vjepa-ball --e003 X --logs .training_queue/logs
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

THRESHOLD = 0.5380124449729919  # score threshold of the scene detector; predictions below it are kept


def gate(table: c.Table, name: str, log: str) -> None:
    """The log reports rejected frames. Their positions and scores must still be in the saved arrays."""
    pattern = r"gate rejected (\d+) frame\(s\): \[([^\]]*)\]\n.*?(\d+)/44 (\S+)/(cam\d):"
    rows = re.findall(pattern, log)
    assert [(clip, camera) for *_, clip, camera in rows] == list(table.views)
    rejected = on_axis = kept = low = low_kept = 0
    for count, frames, _, clip, camera in rows:
        raw, view = table.detectors[name].raw[clip, camera], table.views[clip, camera]
        located = raw["valid"] & np.isfinite(raw["xy"]).all(axis=1) & (raw["xy"] != 0).any(axis=1)
        below = raw["score"] < THRESHOLD
        low, low_kept = low + int(below.sum()), low_kept + int((below & located & (raw["score"] > 0)).sum())
        listed = [int(f) for f in frames.split(",")] if frames else []
        assert len(listed) == int(count)
        index = np.flatnonzero(np.isin(view.frame, listed))
        rejected, on_axis = rejected + len(listed), on_axis + len(index)
        kept += int((located[index] & ~below[index]).sum())
    print(f"{name}: gate rejected {rejected} frames, {on_axis} on the 30 Hz axis, {kept} of them saved with a position"
          f" and score >= threshold; below the threshold {low}, saved with a position {low_kept}")


def main() -> None:
    parser = c.arguments(__doc__)
    parser.add_argument("--logs", type=Path, required=True, help="training queue logs of the val predictions")
    args = parser.parse_args()
    views, saved = c.load_views(args.dataset, args.match), args.scores / "decision"
    roots = {
        "i935": args.scores / "e001/i935", "x3d": args.scores / "e001/x3d-dpt",
        "prior": args.scores / "e001/position-prior", **{s: args.e003 / "val" / s for s in c.SEEDS},
    }
    table = c.Table(views, {name: c.load_detector(root, views) for name, root in roots.items()})
    for seed in c.SEEDS:
        manifest = table.detectors[seed].manifest
        weights = c.digest(args.e003 / f"scene/x3d-dpt-e003-{seed}.pt")
        assert weights == manifest["checkpoint"]["sha256"] and not manifest["uncommitted_source"]
        assert not manifest["settings"]["score_threshold_applied"] and not manifest["settings"]["trajectory_gate_applied"]
    print("views", len(views), "clips", len(table.clips), "frames", sum(len(v.frame) for v in views.values()),
          "observed", sum(len(v.xy) for v in views.values()))

    names = ("x3d-vs-e003", "i935-vs-e003", "e003-vs-i935", "seed-x3d-vs-e003-s42", "seed-x3d-vs-e003-s43")
    saved_groups = {name: c.load(saved / f"{name}.json")["groups"] for name in names}
    reports = {seed: c.load(saved / f"e003-{seed}-report.json")["overall"]["clip_mean"] for seed in c.SEEDS}
    check = c.Comparison()
    for group, select in c.groups(views).items():
        after_before, after_i935, i935_after = (saved_groups[name][group] for name in names[:3])
        for metric, function in c.METRICS.items():
            value = {name: table.rate(name, function, select) for name in table.detectors}
            both = c.mean_runs([value[seed] for seed in c.SEEDS])
            check(f"{group} {metric} x3d", value["x3d"], after_before["baseline"][metric])
            check(f"{group} {metric} e003", both, after_before["candidate"][metric])
            check(f"{group} {metric} e003-x3d", both - value["x3d"], after_before["difference"][metric])
            check(f"{group} {metric} i935", value["i935"], after_i935["baseline"][metric])
            check(f"{group} {metric} e003-i935", both - value["i935"], after_i935["difference"][metric])
            for seed in c.SEEDS:
                row = saved_groups[f"seed-x3d-vs-e003-{seed}"][group]
                check(f"{group} {metric} {seed}", value[seed], row["candidate"][metric])
                check(f"{group} {metric} {seed}-x3d", value[seed] - value["x3d"], row["difference"][metric])
                if group == "overall":
                    check(f"report {metric} {seed}", value[seed], reports[seed][metric])
        for missed, row in (("x3d", after_before), ("i935", after_i935)):
            found = c.mean_runs([table.recovery([missed], seed, select) for seed in c.SEEDS])
            check(f"{group} recovery {missed}->e003", found, row["recovery"]["clip_mean"])
        by_i935, by_prior = (
            c.mean_runs([table.recovery([seed], name, select) for seed in c.SEEDS]) for name in ("i935", "prior")
        )
        check(f"{group} recovery e003->i935", by_i935, i935_after["recovery"]["clip_mean"])
        check(f"{group} recovery e003->i935 - prior", by_i935 - by_prior, i935_after["recovery_minus_reference"])

    for radius in (5, 10, 15):
        value = {name: table.rate(name, lambda e, r=radius: float((e <= r).mean())) for name in table.detectors}
        both = c.mean_runs([value[seed] for seed in c.SEEDS])
        print(f"within {radius} px:", {name: c.show(v) for name, v in value.items()}, "| after - before", c.show(both - value["x3d"]))
    print("s42 misses found by s43:", c.show(table.recovery(["s42"], "s43")))
    for seed in c.SEEDS:
        (log,) = args.logs.glob(f"*e003-val-{seed}.log")
        gate(table, seed, log.read_text())
    check.report()


if __name__ == "__main__":
    main()
