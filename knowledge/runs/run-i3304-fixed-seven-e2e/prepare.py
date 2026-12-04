"""Prepare the fixed-seven GPU comparison inputs and validate both CLI configurations."""

from __future__ import annotations

import json
import os
import runpy
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).absolute().parents[2]
MAIN = REPO.parents[2]
ROOT = Path(__file__).resolve().parent
ARCHIVE = MAIN / ".worktree-outputs/parent-2278-issue-2363-primary"
C1 = REPO / "knowledge/runs/run-i3228-scene-timing"
I2363 = REPO / "knowledge/runs/run-i2363-trt-player-video"
DATASET = ARCHIVE / "i2363/i2363-all-v1/inputs/dataset"
DATA_ROOT = ARCHIVE.parent.resolve(strict=True).parent
SIDE = REPO / "knowledge/runs/run-court-side-video-shared-20261118/side-store"
SIDE_DIGEST = "a5f987bd59d40a2f20d19d7802a4435748f9e23fb61cddc0bc3a7b704d4cd668"
CLIPS = tuple(
    f"video_000/clip_{suffix}"
    for suffix in ("027", "037", "007", "030", "041", "022", "035")
)
WORKTREES = {"before": REPO.with_name("parent-3226-issue-3304-baseline"), "after": REPO}
HEADS = {
    "before": "4642dcf62d02dac6e4693ba6ea69aac9a8f00283",
    "after": "fa8baeb78aa6550ba4e279cf3d661f33d3961cbc",
}
PLACEMENT_OPTIONS = {
    "exclude_single_outlier_view": "false",
    "outlier_view_heading_window_frames": "null",
    "outlier_view_heading_max_deg": "null",
    "gvhmr_boundary_hold": "false",
    "gvhmr_flip_refit_seed_deg": "null",
    "gvhmr_flip_refit_grow_deg": "null",
    "gvhmr_flip_refit_max_deg": "null",
    "gvhmr_flip_refit_sigma_deg": "null",
}


def read(path: Path):
    return json.loads(path.read_bytes())


def write(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def verify(version: str, receipt: Path | None = None) -> None:
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from src.tennis_scene.configuration.pipeline import parse_video_batch_config
    from src.tennis_scene.multiview_scene.configuration import MultiviewSceneConfig
    from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
    from src.tennis_scene.pipeline.orchestration.orchestrator import (
        TennisSceneOrchestrator,
    )
    from src.tennis_scene.pipeline.provenance.artifacts import document_digest
    from src.tennis_scene.scripts.generate_dataset import _compose_pipeline_config
    from src.utils.configuration import PathRole

    cwd = Path.cwd()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != HEADS[version] or cwd != WORKTREES[version]:
        raise ValueError(f"Unexpected checkout for {version}: {head} at {cwd}")
    subprocess.run(["git", "diff", "--quiet", "HEAD"], check=True)
    case = ROOT / version
    invocation = read(case / "invocation.json")
    with initialize_config_dir(
        version_base="1.3", config_dir=str(cwd / "src/tennis_scene/configs")
    ):
        cfg = compose(config_name="run_video_batch", overrides=invocation["overrides"])
        batch = parse_video_batch_config(cfg)
        pipeline_cfg, pipeline = _compose_pipeline_config(
            batch.generation, config_name=batch.pipeline_config
        )
    pipeline_settings = OmegaConf.to_container(pipeline_cfg, resolve=True)
    multiview = MultiviewSceneConfig.from_batch_yaml(
        OmegaConf.to_yaml(pipeline_cfg, resolve=True)
    )
    if multiview.player_placement != pipeline.player_placement:
        raise ValueError(f"Standard and multiview placement differ in {version}")
    if (
        not batch.batching.enabled
        or not batch.record_cuda
        or batch.record_cuda_synchronize
    ):
        raise ValueError(f"Unexpected batch or recording settings in {version}")

    dataset = batch.generation.dataset_directory
    if dataset != case / "dataset":
        raise ValueError(
            f"Expected the private output dataset for {version}: {dataset}"
        )
    pipeline.resolver.validate(PathRole.DATA, dataset)
    dataset_id, prepared = prepare_video_inputs(
        dataset, batch.video_id, batch.generation.clip_ids
    )
    pins = read(ROOT / "inputs.json")
    if tuple(clip.inputs.record.clip_id for clip in prepared) != CLIPS:
        raise ValueError(f"Fixed clip order differs from the benchmark for {version}")
    orchestrator = TennisSceneOrchestrator.from_runtime_config(pipeline)
    court = orchestrator.prepare_video_court()
    if court is None or court.digest != pins["court_digest"]:
        raise ValueError(f"Shared court revision changed for {version}")
    verified_media = 0
    for clip in prepared:
        source = clip.media.source
        saved = pins["clips"][source.clip_id]
        for video in source.videos:
            pipeline.resolver.validate(PathRole.DATA, video.path)
            verified_media += 1
        if (
            clip.inputs.manifest_sha256 != saved["manifest_sha256"]
            or dict(clip.inputs.media_sha256) != saved["media_sha256"]
            or document_digest(source) != saved["source_sha256"]
        ):
            raise ValueError(
                f"Media or source identity changed: {version}/{source.clip_id}"
            )
        court.bind(source)
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized during configuration preflight")
    write(
        case / "resolved-config.json" if receipt is None else receipt,
        {
            "pipeline": pipeline_settings,
            "placement": asdict(pipeline.player_placement),
            "batching": asdict(batch.batching),
            "recording": {
                "cuda": batch.record_cuda,
                "synchronize": batch.record_cuda_synchronize,
                "interval_seconds": batch.record_sample_interval,
            },
            "verified_video_inputs": {
                "dataset_id": dataset_id,
                "clips": len(prepared),
                "media": verified_media,
            },
            "cuda_initialized": False,
        },
    )


def main() -> None:
    from src.tennis_scene.generate_dataset.manifest import load_dataset_manifest
    from src.tennis_scene.multiview_pose.inputs import PinnedCourtSide
    from src.tennis_scene.multiview_scene.inputs import legacy_source
    from src.tennis_scene.pipeline.components.court.court_calibration import (
        CourtCalibrationOutput,
    )
    from src.tennis_scene.pipeline.orchestration.clip_inputs import resolve_dataset_clip
    from src.tennis_scene.pipeline.storage.scene_index import resolve_indexed_scene
    from src.utils.checksum import dual_sha256
    from src.utils.models.tensorrt_artifacts import (
        ENGINE_MANIFEST,
        EXPORT_MANIFEST,
        PLAN_FILE,
        EngineManifest,
        require_digests,
    )

    condition = read(C1 / "condition.json")
    reference = read(I2363 / "condition.json")
    if set(CLIPS) != set(condition["clips"]):
        raise ValueError("The fixed seven clips differ from C1")
    records = load_dataset_manifest(DATASET).clips
    if {name: records[name].num_frames for name in CLIPS} != condition["clips"]:
        raise ValueError("The registered timelines differ from C1")
    helpers = runpy.run_path(str(C1 / "run.py"))
    standard = runpy.run_path(str(I2363 / "run.py"))
    engines = read(I2363 / "qualification-v1.json")["engines"]
    if read(ARCHIVE / "i2363/i2363-qualification-v1/engines.json") != engines:
        raise ValueError("TensorRT asset declarations differ from i2363")
    for model, directory in engines["directories"].items():
        root = ARCHIVE / directory
        engine = EngineManifest.model_validate_json(
            (root / ENGINE_MANIFEST).read_bytes()
        )
        if engine.model_dump(mode="json") != engines["manifests"][model]:
            raise ValueError(f"TensorRT asset differs from i2363: {model}")
        require_digests(
            root,
            {EXPORT_MANIFEST: engine.export_sha256, PLAN_FILE: engine.plan_sha256},
            dual_sha256,
        )
    side = PinnedCourtSide.load(
        SIDE, SIDE_DIGEST, ARCHIVE / "i2363/court", ARCHIVE / "i2363/court-drift"
    )

    input_pins = {}
    for clip in CLIPS:
        record = records[clip]
        inputs = resolve_dataset_clip(DATASET, record)
        player, frozen = helpers["snapshot"](ARCHIVE / "i2363", clip)
        source = legacy_source(frozen, inputs)
        ball = frozen.descriptor("ball_triangulation")
        calibration = helpers["artifact"](
            frozen,
            "court_calibration",
            "local_court_calibration",
            1,
            CourtCalibrationOutput,
        )
        side.bind(source, calibration)
        if (
            helpers["source_of"](player) != source
            or ball["output_schema"] != "external_ball_trajectory"
        ):
            raise ValueError(f"Fixed C1 input mismatch in {clip}")
        input_pins[clip] = {
            "record": record.to_dict(),
            "manifest_sha256": inputs.manifest_sha256,
            "media_sha256": dict(inputs.media_sha256),
            "source_sha256": player.source_sha256,
            "frozen_ball": frozen.references["ball_triangulation"],
            "frozen_calibration": frozen.references["court_calibration"],
            "frozen_alignment": frozen.references["camera_alignment"],
            "frozen_scene": frozen.references["scene_assembly"],
            "frozen_archive": str(resolve_indexed_scene(frozen.document, frozen.root)),
        }
        for version in HEADS:
            target = ROOT / version / "dataset" / record.path
            if (target / "annotations").exists():
                raise ValueError(f"Expected an empty component store: {target}")
            target.mkdir(parents=True)
            shutil.copy2(inputs.manifest_path, target / "clip.json")
            (target / "media").symlink_to(
                (inputs.clip_dir / "media").resolve(strict=True),
                target_is_directory=True,
            )

    write(
        ROOT / "inputs.json",
        {
            "heads": HEADS,
            "clips": input_pins,
            "engines": engines,
            "dataset_manifest_sha256": dual_sha256(DATASET / "dataset.json"),
            "court_digest": reference["court_digest"],
            "drift_digest": reference["court_drift_digest"],
            "ball_side_digest": SIDE_DIGEST,
            "after_cpu_workers": 4,
            "cuda_initialized": False,
        },
    )
    common = standard["engine_overrides"](engines["directories"]) + [
        "output_directory=scene-output",
        "event_detection.method=rule",
        "player_identity_linking.enabled=false",
        "player_association.reuse_clip_embeddings=false",
        *(
            f"player_reconstruction.placement.{name}={value}"
            for name, value in condition["placement"].items()
        ),
    ]
    for version, cwd in WORKTREES.items():
        case = ROOT / version
        shutil.copy2(DATASET / "dataset.json", case / "dataset" / "dataset.json")
        pipeline = list(common)
        if version == "after":
            # Keep the unrelated #3404 placement preset outside this comparison.
            pipeline.extend(
                f"player_reconstruction.placement.{name}={value}"
                for name, value in PLACEMENT_OPTIONS.items()
            )
        overrides = [
            f"paths.data_root={DATA_ROOT}",
            f"paths.output_root={case}",
            f"paths.artifact_root={ARCHIVE}",
            f"paths.checkpoint_root={MAIN / 'ckpt'}",
            f"paths.external_asset_root={MAIN / 'third_party'}",
            f"paths.cache_root={case / 'cache'}",
            f"dataset_directory={(case / 'dataset').relative_to(DATA_ROOT)}",
            "video_id=video_000",
            f"clip_ids=[{','.join(CLIPS)}]",
            "batching.enabled=true",
            "continue_on_error=false",
            "record_cuda=true",
            "record_cuda_synchronize=false",
            "record_sample_interval=0.5",
            "progress_directory=progress",
            f"pipeline_overrides={json.dumps(pipeline)}",
        ]
        write(
            case / "invocation.json",
            {
                "head": HEADS[version],
                "cwd": str(cwd),
                "overrides": overrides,
                "command": [
                    str(cwd / ".venv/bin/python"),
                    "-B",
                    "-m",
                    "src.tennis_scene.scripts.run_video_batch",
                    *overrides,
                ],
                "environment": condition["threads"],
            },
        )
        subprocess.run(
            [
                str(cwd / ".venv/bin/python"),
                "-B",
                str(Path(__file__).absolute()),
                version,
            ],
            cwd=cwd,
            env={**os.environ, **condition["threads"], "PYTHONPATH": "."},
            check=True,
        )

    before, after = (read(ROOT / side / "resolved-config.json") for side in HEADS)
    for arm in (before, after):
        del arm["pipeline"]["paths"]
        for key in PLACEMENT_OPTIONS:
            arm["pipeline"]["player_reconstruction"]["placement"].pop(key, None)
            arm["placement"].pop(key, None)
    worker_count = after["batching"].pop("cpu_workers")
    if before != after or worker_count != 4:
        raise ValueError(
            "Resolved conditions differ outside the declared roots, placement overrides and worker count"
        )
    print(
        f"Prepared both configurations and verified {len(input_pins)} clips / {sum(condition['clips'].values())} frames"
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        verify(sys.argv[1])
    else:
        main()
