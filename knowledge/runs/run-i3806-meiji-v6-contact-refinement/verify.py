"""Check the pinned comparison and the specific regression that prevented adoption."""

import csv
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def incorrect_recall(before, after):
    assert before["reference"] == after["reference"]
    return int(after["tp"]) < int(before["tp"])


def main(folder):
    receipt = json.loads((folder / "summary.json").read_text())
    assert receipt["git_head"] == "9f7efac333fc45e7cda5b68335116210fc6cc9e6"
    assert receipt["inventory"] == {"train": 47, "val": 11, "test": 11}
    assert receipt["scored_splits"] == ["train", "val"]
    points = rows(folder / "points.csv")
    old = {r["clip"]: r for r in points if r["version"] == "baseline"}
    new = {r["clip"]: r for r in points if r["version"] == "combined"}
    assert old.keys() == new.keys() and len(old) == 58
    fixed = [c for c in old if old[c]["winner"]]
    assert len(fixed) == 31
    assert all(
        (old[c]["winner"], old[c]["cause"]) == (new[c]["winner"], new[c]["cause"])
        for c in fixed
    )
    additional = [c for c in new if new[c]["winner"] and not old[c]["winner"]]
    assert (
        additional == ["video_000/clip_016"]
        and new[additional[0]]["winner_match"] == "correct"
    )
    for label, wanted in (("baseline", 9), ("combined", 10)):
        assert (
            sum(r["cause_match"] == "correct" for r in points if r["version"] == label)
            == wanted
        )

    results = {
        (r["split"], r["version"], r["stage"], r["kind"]): r
        for r in rows(folder / "contacts.csv")
    }
    comparisons = [
        (key, r, results[(key[0], "baseline", *key[2:])])
        for key, r in results.items()
        if key[1] == "combined"
    ]
    assert [
        key for key, after, before in comparisons if incorrect_recall(before, after)
    ] == [("val", "combined", "physical", "bounce")]
    assert {
        key
        for key, after, before in comparisons
        if Fraction(int(after["tp"]), int(after["predicted"]))
        < Fraction(int(before["tp"]), int(before["predicted"]))
    } == {("val", "combined", "physical", "bounce")}
    for split, wanted in (("train", "66"), ("val", "15")):
        bounce = results[(split, "combined", "physical", "bounce")]
        assert bounce["certain"] == bounce["certain_correct"] == wanted

    def key(row):
        return row["clip"], row["stage"], row["kind"], row["event_id"], row["frame"]

    misses = rows(folder / "contact-misses.csv")
    baseline_misses = {
        key(r) for r in misses if r["split"] == "val" and r["version"] == "baseline"
    }
    candidate_misses = {
        key(r) for r in misses if r["split"] == "val" and r["version"] == "combined"
    }
    assert candidate_misses - baseline_misses == {
        ("video_000/clip_047", "physical", "bounce", "e007", "282")
    }
    merge = next(
        r
        for r in rows(folder / "merged-audit.csv")
        if r["clip"] == "video_000/clip_047"
    )
    assert (merge["before"], merge["reviewed"], merge["frame"]) == (
        "rule:281:bounce|rule:291:bounce",
        "e007:282|e009:290",
        "291",
    )
    assert min(map(int, merge["support"].split("|"))) == 286
    train_edits = rows(folder / "point-edit-summary.csv")
    assert Counter(r["minimum"] for r in train_edits) == {"1": 4, "2": 6, "3": 1, "": 1}
    scores = rows(folder / "score-series.csv")
    assert len(scores) == 58
    new_point = next(r for r in scores if r["clip"] in additional)
    assert (
        new_point["combined_local_winner_team"] == new_point["reference_winner"] == "A"
    )
    for version in ("baseline", "combined"):
        complete = [r for r in scores if r[f"{version}_score_status"] == "auto"]
        assert len(complete) == 1
        assert all(
            complete[0][f"{version}_score_{side}_json"]
            == complete[0][f"reference_score_{side}_json"]
            for side in ("before", "after")
        )
    print(
        "58点の比較、既決31点の維持、確定バウンド81件、valで失った接触1件を照合した。"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
