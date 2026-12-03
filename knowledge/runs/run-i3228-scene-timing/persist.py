"""Measure progress receipts and marker publication on archived player-only clips."""

from __future__ import annotations

import argparse
import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from run import CONDITION, REPO, cpu_only, head, read_json, snapshot, timed

from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.generate_dataset.manifest import DatasetClipRecord
from src.tennis_scene.pipeline.orchestration.clip_inputs import resolve_dataset_clip
from src.tennis_scene.pipeline.orchestration.dataset_publication import (
    annotation_root,
    publish_annotation,
)
from src.tennis_scene.pipeline.orchestration.video_batch import VideoBatchProgress
from src.tennis_scene.pipeline.runtime.batching import BatchConfig, BatchSizes
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic


def progress_rows(
    output: Path, archived: dict[str, Any], clips: list[str]
) -> dict[str, Any]:
    config = archived["batching"]
    progress = VideoBatchProgress(
        output,
        "video_000",
        archived["pipeline_config_yaml"],
        overwrite=False,
        continue_on_error=archived["continue_on_error"],
        recording_devices=(),
        batching=BatchConfig(**{**config, "sizes": BatchSizes(**config["sizes"])}),
        recording_sample_interval=1.0,
        synchronize_cuda=False,
        record_preflight_failure=False,
    )
    progress.document.update(archived)
    for key in ("clips", "nodes"):
        progress.document[key] = {clip: archived[key][clip] for clip in clips}
    progress.document["targets"] = [
        target for target in archived["targets"] if target["record"]["clip_id"] in clips
    ]
    progress.document["passes"] = []
    result: dict[str, Any] = {}
    for clip in clips:
        times: dict[str, Any] = {}
        for node in (*archived["nodes"][clip], "event_detection"):
            progress.document["active_node"] = [clip, node]
            timed(times, f"{node}/begin", progress.flush)
            progress.document["active_node"] = None
            timed(times, f"{node}/end", progress.flush)
        result[clip] = times
    return {
        "output": str(progress.path),
        "last_file_bytes": progress.path.stat().st_size,
        "node_writes": result,
    }


def publish_saved(i2363, output, history, target):
    record = DatasetClipRecord.from_dict(target["record"])
    original = resolve_dataset_clip(
        (i2363 / "i2363-all-v1/inputs/dataset").resolve(), record
    )
    if (
        original.manifest_sha256 != target["manifest_sha256"]
        or dict(original.media_sha256) != target["media_sha256"]
    ):
        raise ValueError(f"Published clip inputs changed: {record.clip_id}")
    inputs = replace(original, manifest_path=output / record.clip_id / "clip.json")
    identity = history["publication_identity"]
    root = annotation_root(inputs.clip_dir, identity)
    root.mkdir(parents=True)
    saved, _ = snapshot(i2363, record.clip_id)
    # Keep the copied index and immutable files in the scratch store, because
    # the publication verifier rejects export paths resolved outside that store.
    for ref in saved.references.values():
        path = Path(ref["path"]).parent
        shutil.copytree(saved.root / path, root / path)
    exported = saved.document["exports"]["scene"]["files"]
    for ref in exported.values():
        src = Path(ref["path"])
        (root / src).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(saved.root / src, root / src)
    write_json_atomic(root / "scene.json", saved.document)
    exported_path = root / exported["scene"]["path"]
    scene = load_scene_result(exported_path)
    row: dict[str, Any] = {}
    marker = timed(
        row,
        "publish_annotation",
        publish_annotation,
        inputs,
        scene,
        pipeline_config_yaml=history["pipeline_config_yaml"],
        publication_identity=identity,
        expected_scene=exported_path,
    )
    saved.assert_unchanged()
    row.update(
        scene_artifact=saved.references["scene_assembly"],
        scene_sha256=exported["scene"]["sha256"],
        marker=str(marker),
        marker_sha256=dual_sha256(marker),
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i2363", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip", action="append", choices=CONDITION["clips"])
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((REPO / "outputs").resolve()):
        parser.error("Use a new scratch directory under worktree outputs")
    with cpu_only():
        revision = head()
        (path,) = (args.i2363 / "i2363-all-v1/all/progress").glob("*/progress.json")
        archived = read_json(path)
        clips = args.clip or sorted(CONDITION["clips"])
        args.output.mkdir(parents=True)
        result = {
            "head": revision,
            "main_commit": CONDITION["main_commit"],
            "progress_input_sha256": dual_sha256(path),
            "progress": progress_rows(args.output / "progress", archived, clips),
            "publication": {},
            "threads": CONDITION["threads"],
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "argv": os.sys.argv,
        }
        targets = {
            target["record"]["clip_id"]: target for target in archived["targets"]
        }
        for clip in clips:
            result["publication"][clip] = publish_saved(
                args.i2363,
                args.output / "publication",
                archived,
                targets[clip],
            )
            print(f"{clip}: marker published", flush=True)
            write_json_atomic(args.output / "timing.json", result)
        result["cuda_initialized"] = torch.cuda.is_initialized()
        write_json_atomic(args.output / "timing.json", result)


if __name__ == "__main__":
    main()
