"""Offline comparison only. Never used for selection, training or generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef, json_object

from ..features.inputs import INPUT_SHA, MATCH, Row, VideoInputs
from .slots import VERSION
from .tracks import Component


def audit(source: VideoInputs, output: Path) -> Row:
    output = output.resolve(strict=True)
    manifest = json_object((output / "manifest.json").read_bytes(), "skeleton")
    records = manifest["examples"]
    if (
        manifest["version"] != VERSION
        or manifest["inputs_sha256"] != INPUT_SHA
        or [r["file"] for r in records] != [r["file"] for r in source.rows]
    ):
        raise ValueError("Skeleton version, ordering or input manifest mismatch")
    teacher = source.inputs.parent / "teacher"
    labels = json_object((teacher / "manifest.json").read_bytes(), "teacher")
    if labels["inputs_sha256"] != INPUT_SHA or labels["status"] != "reviewed":
        raise ValueError("Expected reviewed teacher for these inputs")
    targets = {r["file"]: r for r in labels["examples"]}
    counts: dict[str, np.ndarray] = {}
    examples = []
    for row, record in zip(source.rows, records, strict=True):
        name = row["file"]
        key = f"clips/{row['clip']}/scene/scene.json"
        index = FileRef(source.data / MATCH / key, source.hashes[key])
        ref = FileRef.from_manifest(
            index.path.parent, index.read_json()["artifacts"]["multiview_scene_inputs"]
        )
        component = Component(ref.path, ref.read_json())
        people = component.payload["people"]
        ids = component.array(people["grouped"]["identities"]).tolist()
        refrows = component.array(people["source_rows"])
        v = people["raw"]["camera_ids"].index(row["camera"])
        with (
            np.load(
                FileRef(output / name, record["sha256"]).verify(), allow_pickle=False
            ) as data,
            np.load(
                FileRef(teacher / name, targets[name]["sha256"]).verify(),
                allow_pickle=False,
            ) as truth,
        ):
            if not np.array_equal(data["frame"], truth["frame"]):
                raise ValueError("Teacher timeline mismatch")
            order = [ids.index(i) for i in truth["player_track_ids"]]
            reference = refrows[order, v][:, data["frame"]].T
            pred = data["rows"]
            valid = data["valid"]
        hits = (pred == reference) & (pred >= 0)
        if pred.shape != (row["frames"], 4) or valid.shape != (*pred.shape, 17):
            raise ValueError("Skeleton shape mismatch")
        swapped = []
        ambiguous = []
        for first, side in [(0, "near"), (2, "far")]:
            sl = slice(first, first + 2)
            alternative = (
                (pred[:, sl] == reference[:, sl][:, ::-1]) & (pred[:, sl] >= 0)
            ).sum()
            if alternative > hits[:, sl].sum():
                swapped.append(side)
            if alternative == hits[:, sl].sum():
                ambiguous.append(side)
            n = hits[:, sl].size
            totals = np.array(
                [
                    n,
                    hits[:, sl].sum(),
                    (pred[:, sl] < 0).sum(),
                    (~valid[:, sl]).sum(),
                    (reference[:, sl] < 0).sum(),
                    ((reference[:, sl] < 0) & (pred[:, sl] < 0)).sum(),
                ],
                np.int64,
            )
            for group in [row["split"], row["split"] + "_" + side]:
                counts.setdefault(group, np.zeros_like(totals))
                counts[group] += totals
        examples.append(
            dict(
                file=name,
                swapped=swapped,
                ambiguous=ambiguous,
                hits=int(hits.sum()),
                total=hits.size,
                empty_slots=(pred < 0).all(0).tolist(),
            )
        )
    summary = {}
    for group, (n, matched, missing, joints, ref_missing, both) in counts.items():
        summary[group] = dict(
            total=int(n),
            hits=int(matched),
            agreement=float(matched / n),
            selected=int(n - missing),
            precision=float(matched / (n - missing)) if n > missing else 0.0,
            missing_rows=float(missing / n),
            missing_joints=float(joints / (17 * n)),
            missing_reference=float(ref_missing / n),
            both_missing=float(both / n),
        )
    return dict(
        summary=summary,
        examples=examples,
        passed=all(summary[k]["precision"] >= 0.97 for k in ("train", "val")),
    )
