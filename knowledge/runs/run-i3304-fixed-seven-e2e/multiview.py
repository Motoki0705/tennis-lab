"""Connect fresh person observations to the pinned C1 ball input in the benchmark."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import shutil
import sys
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from src.tennis_scene.multiview_pose import __main__ as pose_cli
from src.tennis_scene.multiview_pose.inputs import PinnedCourtSide
from src.tennis_scene.multiview_scene import __main__ as scene_cli
from src.tennis_scene.multiview_scene.inputs import legacy_source, read_payload
from src.tennis_scene.multiview_scene.report import scene_fields
from src.tennis_scene.multiview_tracking import __main__ as track_cli
from src.tennis_scene.pipeline.components.ball.ball_reconstruction import (
    BallReconstructionResult,
)
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationOutput,
)
from src.tennis_scene.pipeline.components.scene.assembly import assemble_automatic_scene
from src.tennis_scene.pipeline.orchestration.clip_inputs import (
    resolve_dataset_clip,
    select_dataset_clips,
)
from src.tennis_scene.pipeline.orchestration.dataset_publication import (
    ANNOTATION_RELATIVE_DIR,
    DECLARED_PIPELINE_CONTRACT,
)
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import export_scene
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.inference_recording import InferenceRecorder, span
from src.utils.io import write_json_atomic
from src.utils.video import VideoInfo


def read(path: Path):
    return json.loads(path.read_bytes())


def equal_bytes(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def frozen_view(
    clip, fresh: StoreReader, legacy: StoreReader, side: PinnedCourtSide, target: Path
):
    """Write a valid small scene input with only the archived balls and new observations."""
    source = legacy_source(fresh, clip)
    if fresh.source_sha256 != legacy.source_sha256:
        raise ValueError(f"Fresh and frozen source identities differ: {source.clip_id}")
    calibration = read_payload(
        fresh, "court_calibration", "local_court_calibration", 1, CourtCalibrationOutput
    )
    calibrated, _ = side.bind(source, calibration)
    alignment = read_payload(
        legacy, "camera_alignment", "aligned_cameras", 1, CameraAlignmentOutput
    )
    ball = read_payload(
        legacy,
        "ball_triangulation",
        "external_ball_trajectory",
        1,
        BallReconstructionResult,
    )
    geometry = alignment.geometry
    if (
        geometry is None
        or not ball.trajectory.valid.any()
        or any(
            current.camera_id != frozen.camera_id
            or not np.allclose(current.matrix, frozen.matrix, atol=1e-7, rtol=1e-7)
            for current, frozen in zip(calibrated, geometry.cameras, strict=True)
        )
    ):
        raise ValueError(
            f"Fresh calibration and fixed ball gauge disagree: {source.clip_id}"
        )

    upstream = ["court_calibration"] + [
        f"{node}/{camera}"
        for camera in source.camera_ids
        for node in ("court_detection", "person_detection", "person_pose_features")
    ]
    target.mkdir(parents=True)
    for node in upstream:
        fresh.descriptor(node)
        directory = Path(fresh.references[node]["path"]).parent
        shutil.copytree(
            fresh.root / directory, target / directory, copy_function=os.link
        )
    write_json_atomic(
        target / "scene.json",
        {
            "schema": fresh.document["schema"],
            "source": fresh.source,
            "source_sha256": fresh.source_sha256,
            "revision": 0,
            "exports": {},
            "artifacts": {name: fresh.references[name] for name in upstream},
        },
    )
    store = ClipStore(target, fresh.source, memory_entries=0)
    calibration_ref = store.references()["court_calibration"]

    def publish(node, value, value_type, schema, version, dependencies, legacy_node):
        original = legacy.references[legacy_node]
        return store.publish(
            node,
            value,
            ArtifactCodec(value_type),
            schema=schema,
            version=version,
            identity={
                "input": "fixed_c1_ball",
                "archive": original,
                "dependencies": dependencies,
            },
            dependencies=dependencies,
            provenance={"origin": "import", "archive": original},
        )

    geometry_ref = publish(
        "camera_alignment",
        alignment,
        CameraAlignmentOutput,
        "aligned_cameras",
        1,
        {"calibration": calibration_ref},
        "camera_alignment",
    )
    ball_ref = publish(
        "ball_triangulation",
        ball,
        BallReconstructionResult,
        "external_ball_trajectory",
        1,
        {"alignment": geometry_ref},
        "ball_triangulation",
    )
    scene = assemble_automatic_scene(
        video_paths=source.paths,
        camera_ids=source.camera_ids,
        info=VideoInfo(source.fps, *source.size, source.num_frames),
        court=calibration.court,
        active_indices=tuple(
            view.source_index for view in calibration.calibration.views
        ),
        geometry=geometry,
        grouped_people=None,
        skeleton=None,
        players=None,
        ball=ball,
        metadata={
            "status": "partial",
            "dataset_clip_id": source.clip_id,
            "pipeline_contract": DECLARED_PIPELINE_CONTRACT,
            "external_ball": legacy.descriptor("scene_assembly")["payload"]["metadata"][
                "external_ball"
            ],
        },
    )
    for name, expected in scene_fields(legacy, scene_cli.BALL_FIELDS).items():
        if not equal_bytes(getattr(scene, name), expected):
            raise ValueError(f"Fixed ball bytes changed for {source.clip_id}/{name}")
    scene_ref = publish(
        "scene_assembly",
        scene,
        type(scene),
        "scene_result",
        2,
        {"alignment": geometry_ref, "calibration": calibration_ref, "ball": ball_ref},
        "scene_assembly",
    )
    export_scene(store, scene, scene_ref, node="scene_assembly")


def call_cli(function, args: list[str]) -> int:
    saved = sys.argv
    try:
        sys.argv = [function.__module__, *args]
        return int(function() or 0)
    finally:
        sys.argv = saved


def pose_arguments(
    args: argparse.Namespace,
    observation_store: Path,
    candidates: Path,
    side_digest: str,
) -> list[str]:
    return [
        "--clip-store",
        str(observation_store),
        "--output",
        str(candidates),
        "--side-store",
        str(args.side),
        "--side-digest",
        side_digest,
        "--court-store",
        str(args.court),
        "--drift-store",
        str(args.drift),
    ]


def tracking_arguments(
    observation_store: Path, candidates: Path, tracks: Path
) -> list[str]:
    return [
        "--candidates",
        str(candidates),
        "--observations-store",
        str(observation_store),
        "--players-per-side",
        "2",
        "--output",
        str(tracks),
    ]


def prefix_selection(args: argparse.Namespace, inputs: dict):
    manifest = read(args.standard / "dataset.json")
    chosen = args.clip or list(inputs["clips"])
    manifest["clips"] = [row for row in manifest["clips"] if row["clip_id"] in chosen]
    return manifest, select_dataset_clips(args.standard, chosen)


def prefix(args: argparse.Namespace) -> None:
    inputs = read(args.pins)
    side = PinnedCourtSide.load(
        args.side, inputs["ball_side_digest"], args.court, args.drift
    )
    snapshot = runpy.run_path(str(args.c1 / "run.py"))["snapshot"]
    manifest, records = prefix_selection(args, inputs)
    args.output.mkdir()
    dataset = args.output / "dataset"
    dataset.mkdir()
    write_json_atomic(dataset / "dataset.json", manifest)
    timings = {}

    def measure(key: str, stage: str, function, *params) -> None:
        start = perf_counter()
        with span("postprocess", operation=stage, clip_id=key, node=stage):
            code = function(*params)
        if code:
            raise ValueError(f"{stage} failed for {key}: {code}")
        timings[key][stage] = perf_counter() - start
        write_json_atomic(args.output / "prefix-progress.json", timings)

    for record in records:
        key = record.clip_id
        timings[key] = {}
        _, legacy = snapshot(args.archive, key)
        anchor = inputs["clips"][key]
        for node, field in (
            ("court_calibration", "frozen_calibration"),
            ("camera_alignment", "frozen_alignment"),
            ("ball_triangulation", "frozen_ball"),
            ("scene_assembly", "frozen_scene"),
        ):
            if legacy.references[node] != anchor[field]:
                raise ValueError(f"Fixed C1 input changed: {key}/{node}")
        clip = resolve_dataset_clip(args.standard, record)
        if (
            dict(clip.media_sha256) != anchor["media_sha256"]
            or clip.manifest_sha256 != anchor["manifest_sha256"]
        ):
            raise ValueError(f"Fixed media or manifest changed: {key}")
        fresh = StoreReader(clip.clip_dir / ANNOTATION_RELATIVE_DIR / "scene.json")
        output_clip = dataset / record.path
        output_clip.mkdir(parents=True)
        shutil.copy2(clip.manifest_path, output_clip / "clip.json")
        (output_clip / "media").symlink_to(
            (clip.clip_dir / "media").resolve(strict=True), target_is_directory=True
        )
        observation_store = output_clip / ANNOTATION_RELATIVE_DIR
        candidates, tracks = (
            args.output / "candidates" / key,
            args.output / "tracks" / key,
        )

        measure(
            key,
            "fixed_ball_input",
            frozen_view,
            clip,
            fresh,
            legacy,
            side,
            observation_store,
        )
        measure(
            key,
            "multiview_pose",
            call_cli,
            pose_cli.main,
            pose_arguments(
                args, observation_store, candidates, inputs["ball_side_digest"]
            ),
        )
        measure(
            key,
            "multiview_tracking",
            call_cli,
            track_cli.main,
            tracking_arguments(observation_store, candidates, tracks),
        )


def parse_prefix_args(arguments: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prefix",))
    for name in (
        "pins",
        "c1",
        "archive",
        "standard",
        "side",
        "court",
        "drift",
        "output",
        "recording",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--clip", action="append")
    return parser.parse_args(arguments)


def main() -> int:
    if sys.argv[1] in {"prepare", "run"}:
        # The production CLI's fixed default is synchronized wall. Use the common benchmark setting.
        scene_cli.InferenceRecorder = partial(InferenceRecorder, synchronize_cuda=False)
        if sys.argv[1] == "prepare":
            with InferenceRecorder(Path(os.environ["I3304_PREPARE_RECORDING"])):
                return scene_cli.main()
        return scene_cli.main()
    args = parse_prefix_args(sys.argv[1:])
    with InferenceRecorder(args.recording):
        prefix(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
