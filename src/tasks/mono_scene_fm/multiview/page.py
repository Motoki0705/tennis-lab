"""Build the folder of the page where a person confirms the answers of the AI.

The answers are append-only JSON lines: ``release.jsonl`` and ``end.jsonl``. The last
line of a key counts. The calculated proposal, the answer of the AI and the answer of
the person stay in separate fields. Nothing is published from here.
"""

from __future__ import annotations

import argparse
import shutil
from hashlib import sha256
from pathlib import Path
from typing import Any

import cv2

from src.utils.io import load_json, read_jsonl, save_json

REVIEW_ID = "e028-meiji3-v1"
KINDS = {"release": "T", "end": "E"}
# In this order. The first sheet with the proposed frame is the large one.
SHEETS = {
    "release": {
        "near": "リリースの前後",
        "other": "別のカメラ",
        "wide": "広い範囲（3コマおき）",
    },
    "end": {
        "second": "2回目に落ちる前後",
        "first": "1回目に落ちる前後",
        "bounce": "落ちる前後の拡大",
        "other_bounce": "別のカメラの拡大",
        "end": "その後のようす",
        "court": "コート全体",
    },
}


def latest(rows: list[dict[str, Any]], kind: str) -> dict[str, dict[str, Any]]:
    """The answer that counts for each key."""
    result = {}
    for row in rows:
        frame = isinstance(row["ai"], int)
        if row["kind"] != kind or frame != (row["verdict"] == "frame"):
            raise ValueError(f"{row['key']}: inconsistent answer")
        result[row["key"]] = row
    return result


def rank(answer: dict[str, Any], hidden: bool) -> int:
    """0: the person must look, 1: small doubt, 2: two sources agree clearly."""
    calculated, ai, sure = answer["calculated"], answer["ai"], answer["conf"] == 2
    if answer["verdict"] == "cannot_tell" or calculated is None or hidden:
        return 0
    if answer["verdict"] == "before_clip":
        return 2 if sure else 0
    if answer["kind"] == "end":
        return 2 if sure and ai == calculated else 0
    if abs(ai - calculated) >= 2:
        return 0
    return 2 if sure else 1


def pictures(answer: dict[str, Any], sheets: dict[str, Any]) -> list[dict[str, Any]]:
    """Sheets in display order. The proposed frame must be in the first one."""
    names = SHEETS[answer["kind"]]
    shown = [dict(label=names[n], **sheets[n]) for n in names if n in sheets]
    if answer["verdict"] == "frame":
        shown.sort(key=lambda s: answer["ai"] not in s["frames"])
        if answer["ai"] not in shown[0]["frames"]:
            raise ValueError(f"{answer['key']}: no picture shows the proposed frame")
    return shown


def build_items(
    points: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    sheets: dict[str, dict[str, Any]],
    choices: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    by_key = {f"{p['clip'].replace('/', '-')}-{p['point']}": p for p in points}
    numbers = {key: i for i, key in enumerate(by_key)}
    items = []
    for a in answers:
        key, kind = a["key"], a["kind"]
        point = by_key[key]
        items.append(
            dict(
                task_id=f"E028-{KINDS[kind]}{numbers[key]:03d}",
                kind=kind,
                clip=point["clip"],
                point=point["point"],
                serve_id=point["serve_id"],
                serve_frame=point["serve_frame"],
                calculated=a["calculated"],
                proposal=a["ai"],
                verdict=a["verdict"],
                conf=a["conf"],
                reason=a["reason"],
                rank=rank(a, kind == "release" and "other" in sheets[key]),
                choices=choices.get(key, []) if kind == "end" else [],
                sheets=pictures(a, sheets[key]),
            )
        )
    ids = [i["task_id"] for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate task")
    # The end of a point is the harder question, so it comes first within a rank.
    return sorted(items, key=lambda i: (i["rank"], i["kind"] != "end", i["task_id"]))


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def build(proposal: Path, answers: Path, sheets: Path, output: Path) -> dict[str, Any]:
    """Every toss, and every end that is in doubt and not yet decided, is an item."""
    points = load_json(proposal / "points.json")
    doubtful = {
        f"{r['clip'].replace('/', '-')}-{r['point']}"
        for r in load_json(proposal / "review.json")
        if r["kind"] != "release"
    }
    release = latest(read_jsonl(answers / "release.jsonl"), "release")
    end = latest(read_jsonl(answers / "end.jsonl"), "end")
    keys = {f"{p['clip'].replace('/', '-')}-{p['point']}" for p in points}
    if release.keys() != keys or end.keys() != keys:
        raise ValueError("Expected one toss and one end for every point")
    decided = load_json(answers / "decided.json")
    if unknown := decided.keys() - keys:
        raise ValueError(f"Unknown decided ends: {sorted(unknown)}")
    asked = [
        a
        for key, a in end.items()
        if key not in decided
        and (key in doubtful or a["conf"] == 0 or a["ai"] != a["calculated"])
    ]
    tiles = {key: load_json(sheets / f"{key}.json")["sheets"] for key in keys}
    choices = load_json(answers / "choices.json")
    items = build_items(points, [*release.values(), *asked], tiles, choices)

    (output / "img").mkdir(parents=True)  # never mix two versions
    for item in items:
        for picture in item["sheets"]:
            source = sheets / picture["file"]
            image = cv2.imread(str(source))
            if image is None or image.shape[:2] != (
                picture["height"],
                picture["width"],
            ):
                raise ValueError(f"{source}: missing or different size")
            picture["file"] = f"img/{source.name}"
            shutil.copyfile(source, output / picture["file"])
    document = dict(
        review_id=REVIEW_ID,
        source_sha256={
            "manifest.json": digest(proposal / "manifest.json"),
            **{p.name: digest(p) for p in sorted(answers.iterdir()) if p.is_file()},
        },
        items=items,
    )
    save_json(document, output / "items.json")
    shutil.copyfile(Path(__file__).with_name("page.html"), output / "index.html")
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("proposal", "answers", "sheets", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    items = build(args.proposal, args.answers, args.sheets, args.output)["items"]
    for kind in KINDS:
        ranks = [i["rank"] for i in items if i["kind"] == kind]
        print(kind, len(ranks), [ranks.count(r) for r in range(3)])


if __name__ == "__main__":
    main()
