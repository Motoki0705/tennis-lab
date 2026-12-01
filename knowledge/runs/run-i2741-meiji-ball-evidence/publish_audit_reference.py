"""Resolve a frozen blind review journal to the #2831 sparse reference format."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.tennis_scene.ground_truth import ReferenceIdentity
from src.utils.checksum import dual_sha256
from src.utils.io import load_json, write_json_atomic

CAMERAS = ("cam0", "cam1", "cam2", "cam3")
NO_CENTER = {"occluded", "out_of_frame", "unknown"}
LETTERS = set("ABCDEFGHI")


def resolve_answer(
    decision: dict[str, Any], marks: list[dict[str, Any]], size: tuple[int, int],
) -> tuple[str, list[float] | None]:
    answer = decision["answer"]
    required = {"case_id", "answer", "reason"}
    if answer == "coordinate":
        required.add("center_px")
    note = decision["reason"]
    if set(decision) != required or not isinstance(note, str) or not note.strip():
        raise ValueError("A review answer must have the required fields and a visual reason")
    if answer in NO_CENTER:
        return answer, None
    if answer == "coordinate":
        center = decision["center_px"]
    elif answer in LETTERS:
        matching_marks = [mark for mark in marks if mark["label"] == answer]
        if len(matching_marks) != 1:
            raise ValueError(f"Mark {answer} is missing or ambiguous")
        center = matching_marks[0]["xy_px"]
    else:
        raise ValueError(f"Unknown audit answer: {answer!r}")
    if (not isinstance(center, list) or len(center) != 2
            or any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < limit
                   for value, limit in zip(center, size, strict=True))):
        raise ValueError("A visible ball center must be inside the native frame")
    return "visible", center


def verify_sheet(root: Path, asset: dict[str, Any]) -> None:
    path = root / asset["path"]
    if path.parent != root or dual_sha256(path) != asset["sha256"]:
        raise ValueError(f"Audit sheet hash mismatch: {asset['path']}")


def publish(
    manifest_path: Path, selection: Path, sheets: Path, decisions_path: Path, output: Path,
) -> None:
    # Freeze the exact observation journal before resolving any annotation origin.
    journal = decisions_path.read_bytes()
    answers = [json.loads(line) for line in journal.splitlines()]
    decisions = {answer["case_id"]: answer for answer in answers}
    if len(answers) != 600 or len(decisions) != len(answers):
        raise ValueError("Exactly 600 distinct decisions are required for publication")
    decisions_sha256 = hashlib.sha256(journal).hexdigest()
    manifest = load_json(manifest_path)
    render_path, key_path = selection / "render-input.json", selection / "private-key.json"
    receipt_path = sheets / "sheets.json"
    render_rows, key, receipt = (load_json(path) for path in (render_path, key_path, receipt_path))
    renders = {row["case_id"]: row for row in render_rows}
    cases = {row["case_id"]: row for row in key["cases"]}
    manifest_sha256 = dual_sha256(manifest_path)
    render_sha256 = dual_sha256(render_path)
    if (cases.keys() != decisions.keys() or renders.keys() != cases.keys() or receipt["cases"].keys() != cases.keys()
            or not receipt["input_manifest_sha256"] == key["input_manifest_sha256"] == manifest_sha256
            or receipt["render_input_sha256"] != render_sha256):
        raise ValueError("The review must cover each pinned sheet and source case exactly once")

    by_clip = defaultdict(list)
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    kinds: dict[str, Counter[str]] = defaultdict(Counter)
    by_assignment: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    for case_id, selection_row in sorted(cases.items()):
        clip_id, camera, frame = (selection_row[key] for key in ("clip_id", "camera", "frame"))
        clip = manifest["clips"][clip_id]
        size = tuple(clip["size_wh"])
        split = selection_row["split"]
        take = selection_row["assignment"]
        clean_marks = [{"label": mark["label"], "xy_px": mark["xy_px"]} for mark in selection_row["marks"]]
        if (renders[case_id] != {"case_id": case_id, "clip_id": clip_id, "camera": camera,
                                "frame": frame, "marks": clean_marks}
                or tuple(receipt["cases"][case_id]["size_wh"]) != size
                or split != clip["split"] or camera not in CAMERAS or not 0 <= frame < clip["frames"]):
            raise ValueError(f"Audit sheet timeline or marks do not match {case_id}")
        sheet = receipt["cases"][case_id]
        for asset in [sheet["overview"], *sheet["tiles"]]:
            verify_sheet(sheets, asset)
        decision = decisions[case_id]
        state, center = resolve_answer(decision, clean_marks, size)
        by_clip[clip_id].append({"camera_id": camera, "frame_index": frame, "state": state, "center_px": center})
        counts[split].update([state])
        kinds[split].update(["mark" if decision["answer"] in LETTERS else decision["answer"]])
        by_assignment[split][take].update([state])
    if {split: sum(values.values()) for split, values in counts.items()} != {"val": 300, "test": 300}:
        raise ValueError("Published references must cover both 300-case splits")

    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".audit-reference-", dir=output.parent) as tmp:
        staging = Path(tmp)
        references = {}
        for clip_id, rows in sorted(by_clip.items()):
            clip = manifest["clips"][clip_id]
            if len({(row["camera_id"], row["frame_index"]) for row in rows}) != len(rows):
                raise ValueError(f"Audit reference contains duplicate camera-frames: {clip_id}")
            identity = ReferenceIdentity(clip_id, CAMERAS, clip["frames"], clip["fps"], tuple(clip["size_wh"]),
                                         {camera: clip["media"][camera]["sha256"] for camera in CAMERAS})
            relpath = f"{clip_id}.json"
            dest = staging / relpath
            write_json_atomic(dest, {"schema": "ball_2d_visual_audit.v1", "identity": identity,
                                     "rows": sorted(rows, key=lambda row: (row["camera_id"], row["frame_index"]))})
            references[clip_id] = {"path": relpath, "rows": len(rows), "sha256": dual_sha256(dest)}
        write_json_atomic(staging / "audit-reference-manifest.json", {
            "input_manifest_sha256": manifest_sha256, "render_input_sha256": render_sha256,
            "private_key_sha256": dual_sha256(key_path), "sheets_sha256": dual_sha256(receipt_path),
            "blind_decisions_sha256": decisions_sha256, "states_by_split": counts, "answers_by_split": kinds,
            "states_by_assignment": by_assignment, "references": references,
        })
        staging.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--sheets", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publish(args.input_manifest, args.selection, args.sheets, args.decisions, args.output)


if __name__ == "__main__":
    main()
