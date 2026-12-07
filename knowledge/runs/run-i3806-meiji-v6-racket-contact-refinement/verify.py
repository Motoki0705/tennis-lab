"""Recheck the review-fixed comparison against the saved point and contact tables."""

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
    for group in methods.values():
        assert group.keys() == before.keys()
        assert Counter(r["split"] for r in group.values() if r["winner"]) == {
            "train": 25, "val": 6,
        }
        assert all(outcome(row) == outcome(group[clip]) for clip, row in before.items())
        assert all(r["winner_match"] == "correct" for r in group.values() if r["winner"])
        causes = Counter(r["cause_match"] for r in group.values())
        assert causes == {"reference_unresolved": 37, "held": 12, "correct": 9}

    assert after["video_000/clip_016"]["hold"] == "contact_side_unknown"
    changed_holds = [clip for clip in before if before[clip]["hold"] != after[clip]["hold"]]
    assert changed_holds == ["video_000/clip_033"]
    assert before[changed_holds[0]]["hold"] == "same_side_or_unresolved_consecutive_contacts"
    assert after[changed_holds[0]]["hold"] == "near_line"

    scores = read_rows(folder / "score-series.csv")
    assert len(scores) == 58
    for method in ("baseline", "combined"):
        [confirmed] = [r for r in scores if r[f"{method}_score_status"] == "auto"]
        assert confirmed["clip"] == "video_000/clip_000"
        assert all(
            confirmed[f"{method}_score_{side}_json"] == confirmed[f"reference_score_{side}_json"]
            for side in ("before", "after")
        )


def verify_contacts(folder):
    rows = read_rows(folder / "contacts.csv")
    groups = {(r["split"], r["version"], r["stage"], r["kind"]): r for r in rows}
    assert len(groups) == len(rows) == 88
    comparisons = [
        (key, groups[(key[0], "baseline", *key[2:])], new)
        for key, new in groups.items()
        if key[1] == "combined"
    ]
    assert len(comparisons) == 22
    improvements = set()
    for (split, _, stage, kind), before, after in comparisons:
        assert (before["tp"], before["reference"]) == (after["tp"], after["reference"])
        old_precision = Fraction(int(before["tp"]), int(before["predicted"]))
        new_precision = Fraction(int(after["tp"]), int(after["predicted"]))
        assert new_precision >= old_precision
        if new_precision > old_precision:
            improvements.add((split, stage, kind))
        assert after["dup"] == before["dup"]
        certainty_only = groups[(split, "certain_bounce", stage, kind)]
        assert all(
            before[key] == value
            for key, value in certainty_only.items()
            if key not in {"version", "certain", "certain_correct"}
        )
        if kind != "bounce":
            assert after["certain"] == "0"
    assert improvements == {("val", stage, "shot") for stage in ("physical", "role", "planning_role")}
    for split, certain_count, duplicates in (("train", "66", "8"), ("val", "15", "1")):
        certain = groups[(split, "combined", "physical", "bounce")]
        assert certain["certain"] == certain["certain_correct"] == certain_count
        assert certain_count == groups[(split, "certain_bounce", "physical", "bounce")]["certain"]
        assert groups[(split, "combined", "physical", "shot")]["dup"] == duplicates
    assert groups[("val", "baseline", "physical", "shot")]["fp"] == "17"
    assert groups[("val", "combined", "physical", "shot")]["fp"] == "16"
    for split, correct, total in (("train", "48", "56"), ("val", "10", "14")):
        certain = groups[(split, "combined", "role", "bounce")]
        assert (certain["certain_correct"], certain["certain"]) == (correct, total)

    [merge] = read_rows(folder / "merged-rackets.csv")
    assert (merge["clip"], merge["split"], merge["source_candidates"], merge["kind"]) == (
        "video_000/clip_033", "val", "rule:329:shot,rule:336:shot", "shot",
    )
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
    assert receipt["git_head"] == "b22a8f9a6043c3ebf531b90f1772773a632f9533"
    assert receipt["inventory"] == {"train": 47, "val": 11, "test": 11}
    assert receipt["scored_splits"] == ["train", "val"]
    verify_points(folder)
    verify_contacts(folder)
    print("58点を照合し、既決31点の維持、新規確定0点、全種類の再現率の維持、valの物理打球の誤検出17→16件、確定バウンド81/81件を確認した。")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
