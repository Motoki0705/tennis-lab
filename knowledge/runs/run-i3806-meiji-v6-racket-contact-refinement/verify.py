"""Recheck the adoption criteria against the fixed point and contact tables."""

import csv
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def outcome(row):
    return row["winner"], row["cause"]


def verify_points(folder):
    rows = read_rows(folder / "points.csv")
    methods = {
        method: {r["clip"]: r for r in rows if r["version"] == method}
        for method in ("baseline", "merge_duplicates", "certain_bounce", "combined")
    }
    before, after = methods["baseline"], methods["combined"]
    assert len(before) == 58 and len(rows) == 4 * len(before)
    assert Counter(r["split"] for r in before.values()) == {"train": 47, "val": 11}
    assert all(group.keys() == before.keys() for group in methods.values())
    assert all(
        outcome(row) == outcome(methods["certain_bounce"][clip])
        for clip, row in before.items()
    )
    for method, expected in (
        ("baseline", {"train": 25, "val": 6}),
        ("merge_duplicates", {"train": 26, "val": 6}),
        ("certain_bounce", {"train": 25, "val": 6}),
        ("combined", {"train": 26, "val": 6}),
    ):
        group = methods[method]
        assert Counter(r["split"] for r in group.values() if r["winner"]) == expected
        assert all(
            outcome(row) == outcome(group[clip])
            for clip, row in before.items()
            if row["winner"]
        )

    newly_decided = [
        clip for clip, row in after.items() if row["winner"] and not before[clip]["winner"]
    ]
    assert newly_decided == ["video_000/clip_016"]
    point = after[newly_decided[0]]
    assert outcome(point) == ("-1", "out_wide")
    assert point["winner_match"] == point["cause_match"] == "correct"
    for method, matching in (("baseline", 9), ("combined", 10)):
        outcomes = Counter(r["cause_match"] for r in methods[method].values())
        assert outcomes["correct"] == matching and outcomes["held"] == 21 - matching
        assert outcomes["incorrect"] == 0

    scores = read_rows(folder / "score-series.csv")
    assert len(scores) == 58
    point_score = next(r for r in scores if r["clip"] == newly_decided[0])
    assert point_score["combined_local_winner_team"] == point_score["reference_winner"] == "A"
    for method in ("baseline", "combined"):
        [confirmed] = [r for r in scores if r[f"{method}_score_status"] == "auto"]
        assert all(
            confirmed[f"{method}_score_{side}_json"] == confirmed[f"reference_score_{side}_json"]
            for side in ("before", "after")
        )


def verify_contacts(folder):
    groups = {
        (r["split"], r["version"], r["stage"], r["kind"]): r
        for r in read_rows(folder / "contacts.csv")
    }
    comparisons = [
        (key, groups[(key[0], "baseline", *key[2:])], new)
        for key, new in groups.items()
        if key[1] == "combined"
    ]
    assert len(comparisons) == 22
    for (split, _, stage, kind), before, after in comparisons:
        assert (before["tp"], before["reference"]) == (after["tp"], after["reference"])
        assert Fraction(int(after["tp"]), int(after["predicted"])) >= Fraction(
            int(before["tp"]), int(before["predicted"])
        )
        assert int(after["dup"]) <= int(before["dup"])
        certainty_only = groups[(split, "certain_bounce", stage, kind)]
        assert all(
            before[key] == value
            for key, value in certainty_only.items()
            if key not in {"version", "certain", "certain_correct"}
        )
        if kind != "bounce":
            assert after["certain"] == "0"
    for split, possible in (("train", "66"), ("val", "15")):
        certain = groups[(split, "combined", "physical", "bounce")]
        assert certain["certain"] == certain["certain_correct"] == possible
        assert certain["certain"] == groups[(split, "certain_bounce", "physical", "bounce")]["certain"]
    for stage in ("physical", "role"):
        before, after = (
            groups[("train", method, stage, "shot")] for method in ("baseline", "combined")
        )
        assert int(after["dup"]) == int(before["dup"]) - 1

    merges = read_rows(folder / "merged-rackets.csv")
    assert [(r["clip"], r["source_candidates"], r["kind"]) for r in merges] == [
        ("video_000/clip_016", "rule:846:shot,rule:853:shot", "shot"),
        ("video_000/clip_033", "rule:329:shot,rule:336:shot", "shot"),
    ]
    misses = read_rows(folder / "contact-misses.csv")
    assert not any(
        r["clip"] == "video_000/clip_047"
        and r["version"] == "combined"
        and r["stage"] == "physical"
        and r["event_id"] in {"e007", "e009"}
        for r in misses
    )


def main(folder):
    receipt = json.loads((folder / "summary.json").read_text())
    assert receipt["git_head"] == "67976d1cfff85437883c4cbb6b86004830ce4016"
    assert receipt["inventory"] == {"train": 47, "val": 11, "test": 11}
    assert receipt["scored_splits"] == ["train", "val"]
    verify_points(folder)
    verify_contacts(folder)
    print("58点を照合し、既決31点の維持、勝者の増分1点、再現率の維持、確定バウンド81/81件を確認した。")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
