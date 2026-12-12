"""Compare the installed CLIP-ReID, HMR2 and GVHMR engines on fixed clip_027 inputs."""

import argparse
import json
import operator
import subprocess
from contextlib import closing
from dataclasses import asdict, replace
from hashlib import file_digest, sha256
from itertools import islice
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from src.submodules.models.gvhmr.mesh_recovery import SmplCoco17Reconstructor
from src.tasks.person_tracking.features import UnpromptedEncoder, iter_appearance_crops
from src.tasks.player_association.appearance.encoders import (
    CLIP_REID_PROFILE,
    ClipReIDEncoder,
    encoder_weights,
)
from src.tennis_scene.pipeline.components.body.body_view_selection import (
    BodyViewSelectionOutput,
)
from src.tennis_scene.pipeline.components.body.gvhmr import GVHMRInput, GVHMRModule
from src.tennis_scene.pipeline.components.body.hmr2_features import (
    HMR2FeaturesInput,
    HMR2FeaturesModule,
    HMR2FeaturesOutput,
)
from src.tennis_scene.pipeline.runtime.batching import SourceMemory, WorkingMemory
from src.tennis_scene.pipeline.runtime.inference_runtime import InferenceRuntime
from src.tennis_scene.pipeline.runtime.model_resources import appearance_model
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipArtifactReader
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_source import read_scene_source
from src.tennis_scene.scripts.tensorrt import _pipeline
from src.utils.inference_benchmark import ParityResult
from src.utils.inference_parity import PARITY_RULES, BodyOutput, compare_bodies
from src.utils.io import write_json_atomic
from src.utils.models.tensorrt_artifacts import PLAN_FILE
from src.utils.video import OpenCVVideoFrameReader

BUNDLE_INVENTORY = Path(
    "knowledge/runs/run-i3476-tensorrt-install-parity/engine-inventory.json"
)
FRAME_IDS = (0, 60, 120, 180, 234)


def sha256_file(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def load_inputs(scene, pinned):
    index = json.loads((scene / "scene.json").read_text())
    if index["source_sha256"] != pinned["source_sha256"]:
        raise ValueError("Clip source differs from the smoke run")
    source = read_scene_source(scene, index["source"])
    if source.clip_id != pinned["registered_clip"] or set(source.camera_ids) != set(
        pinned["media_sha256"]
    ):
        raise ValueError("The clip or its camera IDs differ")
    for video in source.videos:
        actual = sha256_file(video.path)
        if actual != video.sha256 or actual != pinned["media_sha256"][video.camera_id]:
            raise ValueError(f"Video digest changed for {video.camera_id}")
    reader = ClipArtifactReader(scene, index["source_sha256"])
    refs = {node: ArtifactRef(**row) for node, row in pinned["body_inputs"].items()}
    for node, ref in refs.items():
        if asdict(ref) != index["artifacts"][node]:
            raise ValueError(f"Unexpected {node} artifact")
    gvhmr = reader.descriptor(refs["gvhmr"])
    if gvhmr["dependencies"] != {
        "selection": asdict(refs["body_view_selection"]),
        "features": asdict(refs["hmr2_features"]),
    }:
        raise ValueError(
            "The pinned observations and features must be those used by the smoke run"
        )
    selection = reader.load(
        refs["body_view_selection"], ArtifactCodec(BodyViewSelectionOutput)
    )
    cached = reader.load(refs["hmr2_features"], ArtifactCodec(HMR2FeaturesOutput))
    # The descriptor keeps absolute paths. Use the verified media in the supplied scene.
    selection = BodyViewSelectionOutput(
        tuple(
            replace(
                body,
                requests=tuple(
                    replace(request, video_path=source.video(body.camera_id).path)
                    for request in body.requests
                ),
            )
            for body in selection.selections
        )
    )
    inputs = GVHMRInput(source, selection, cached)
    inputs.validate()
    return inputs


def engine_evidence(spec, inventory, checkpoint_root):
    path = spec.weights[f"engine_0/{PLAN_FILE}"]
    directory = path.parent.resolve().relative_to(checkpoint_root.resolve()).as_posix()
    expected = inventory[directory]
    if spec.settings["engines"] != [expected["engine"]] or spec.dtype != "float16":
        raise ValueError(f"Installed plan does not match the inventory: {path}")
    if sha256_file(path) != expected["engine"]["plan_sha256"]:
        raise ValueError(f"Plan digest mismatch: {path}")
    return {
        "path": directory,
        "engine": expected["engine"],
        "export": expected["export"],
    }


def clip_crops(source, boxes, encoder):
    expected = {
        f"{camera}/{frame}" for camera in source.camera_ids for frame in FRAME_IDS
    }
    if boxes.keys() != expected:
        raise ValueError("CLIP frames differ from the fixed RTMPose-X frames")
    ids, pixels = [], []
    for video in source.videos:
        with closing(iter(OpenCVVideoFrameReader(video.path))) as frames:
            for packet in frames:
                if packet.index not in FRAME_IDS:
                    continue
                key = f"{video.camera_id}/{packet.index}"
                rows = np.asarray(boxes[key], dtype=np.float32)
                if rows.shape != (4, 4):
                    raise ValueError(f"Unexpected fixed boxes at {key}")
                for crop in iter_appearance_crops(
                    packet.index, packet.frame, np.arange(4), rows, None, encoder
                ):
                    ids.append(f"{key}/{crop.row}")
                    pixels.append(crop.pixels)
    if len(pixels) != 80:
        raise ValueError(f"Expected 80 eligible CLIP crops, got {len(pixels)}")
    return ids, torch.stack(pixels)


def compare_clip_features(a, b):
    if a.shape != b.shape or a.ndim != 2 or not len(a):
        raise ValueError("CLIP must preserve the crop and embedding axes")
    a, b = a.astype(np.float64), b.astype(np.float64)
    a_norm, b_norm = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    if not (
        np.isfinite(a).all()
        and np.isfinite(b).all()
        and (a_norm > 0).all()
        and (b_norm > 0).all()
    ):
        raise ValueError("CLIP embeddings must be finite nonzero vectors")
    metrics = {
        "feature_cosine_p05": float(
            np.percentile((a * b).sum(axis=-1) / (a_norm * b_norm), 5)
        ),
        "feature_relative_l2_p95": float(
            np.percentile(np.linalg.norm(a - b, axis=-1) / a_norm, 95)
        ),
    }
    rules = {name: PARITY_RULES[name] for name in metrics}
    comparisons = {">=": operator.ge, "<=": operator.le}
    failures = [
        f"{name}={metrics[name]:.8g} requires {rule.comparison} {rule.limit:g}"
        for name, rule in rules.items()
        if not comparisons[rule.comparison](metrics[name], rule.limit)
    ]
    return ParityResult(
        not failures,
        {"checked_ids": len(a), **metrics},
        ", ".join(failures) or None,
        {
            "reference": "same model PT32",
            "quantile_method": "linear",
            "rules": {name: asdict(rule) for name, rule in rules.items()},
        },
    )


def clip_comparison(source, boxes, specs, batch_size):
    pt_key, trt_key = (source.clip_id, "clip_pt32"), (source.clip_id, "clip_trt16")
    with InferenceRuntime(
        {pt_key: {"encoder": specs[0]}, trt_key: {"encoder": specs[1]}}
    ) as runtime:
        with runtime.node(pt_key) as models:
            encoder = models.borrow("encoder")
            ids, crops = clip_crops(source, boxes, UnpromptedEncoder(encoder, 1280))
            pt = torch.cat(
                [encoder.embed(batch) for batch in crops.split(batch_size)]
            ).numpy()
            del encoder
        with runtime.node(trt_key) as models:
            encoder = models.borrow("encoder")
            trt = torch.cat(
                [encoder.embed(batch) for batch in crops.split(batch_size)]
            ).numpy()
            del encoder
    return (
        asdict(compare_clip_features(pt, trt)),
        ids,
        sha256(crops.numpy().tobytes()).hexdigest(),
    )


def hmr2_features(inputs, modules, specs, batch_size):
    keys = tuple((inputs.source.clip_id, f"hmr2_{mode}") for mode in ("pt32", "trt16"))
    pixel_digest = sha256()
    with (
        InferenceRuntime(dict(zip(keys, specs, strict=True))) as runtime,
        runtime.batch(keys) as models,
    ):
        memories = [SourceMemory(WorkingMemory(128 << 20)) for _ in keys]
        sources = [
            mod.open_batch(inputs.source.clip_id, inputs, models[key], mem)
            for mod, key, mem in zip(modules, keys, memories, strict=True)
        ]
        try:
            # Share the production crop batch. Both writers enforce address coverage.
            while batch := list(islice(sources[0].units, batch_size)):
                for unit in batch:
                    pixel_digest.update(unit.payload.numpy().tobytes())
                for mod, key, source in zip(modules, keys, sources, strict=True):
                    for unit, feature in zip(
                        batch, mod.infer_batch(batch, models[key]), strict=True
                    ):
                        source.write(unit, feature)
            pt, trt = (source.finish() for source in sources)
        finally:
            for source, mem in zip(sources, memories, strict=True):
                source.units.close()
                mem.close()
    return pt, trt, pixel_digest.hexdigest()


def recover_bodies(
    module, spec, projection, inputs, feature_sets, *, include_features=False
):
    outputs = []
    key = (inputs.source.clip_id, "gvhmr")
    with InferenceRuntime({key: spec}) as runtime, runtime.node(key) as models:
        for features in feature_sets:
            recovered = module.process_with_models(
                replace(inputs, features=features), models
            )
            rows = {}
            for body, features_body in zip(
                recovered.bodies, features.bodies, strict=True
            ):
                for number, (segment, feature) in enumerate(
                    zip(body.segments, features_body.segments, strict=True)
                ):
                    params = segment.parameters
                    rows[f"{body.camera_id}/{body.person_id}/{number}"] = BodyOutput(
                        joints=projection.reconstruct(params.tensors()).numpy(),
                        rotations=np.concatenate(
                            (
                                params.global_orient[:, None, :],
                                params.body_pose.reshape(-1, 21, 3),
                            ),
                            axis=1,
                        ),
                        translation=params.transl,
                        frame_ids=tuple(segment.source_frames.tolist()),
                        features=feature.features if include_features else None,
                        betas=params.betas,
                    )
            outputs.append(rows)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("pinned_inputs", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError(args.receipt)
    started = perf_counter()
    cv2.setNumThreads(1)
    pinned = json.loads(args.pinned_inputs.read_text())
    inputs = load_inputs(args.scene.resolve(), pinned)
    if args.check_inputs:
        print(
            [
                (
                    body.camera_id,
                    body.person_id,
                    [len(s.source_frames) for s in body.segments],
                )
                for body in inputs.features.bodies
            ]
        )
        return

    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    trt = _pipeline([])
    gvhmr_batch = trt.people.runtime.gvhmr.batch_size
    pt = _pipeline(
        [
            "people_runtime=pytorch",
            f"people_models.runtime.gvhmr.batch_size={gvhmr_batch}",
        ]
    )
    weights = encoder_weights(
        CLIP_REID_PROFILE,
        checkpoint_root=trt.roots.checkpoint_root,
        external_root=trt.roots.external_asset_root,
    )
    device = trt.people.runtime.device
    pt_clip, trt_clip = (
        appearance_model(
            CLIP_REID_PROFILE,
            weights,
            device,
            lambda: ClipReIDEncoder(CLIP_REID_PROFILE, weights, device),
            clip=cfg.people.runtime.clip_reid,
        )
        for cfg in (pt, trt)
    )
    hmr_modules = tuple(HMR2FeaturesModule(cfg.people) for cfg in (pt, trt))
    hmr_specs = tuple(module.model_specs() for module in hmr_modules)
    gv_modules = tuple(GVHMRModule(cfg.people) for cfg in (pt, trt))
    gv_specs = tuple(module.model_specs() for module in gv_modules)
    inventory = json.loads(BUNDLE_INVENTORY.read_text())["bundles"]
    engines = {
        name: engine_evidence(spec, inventory, trt.roots.checkpoint_root)
        for name, spec in (
            ("clip", trt_clip),
            ("hmr2", hmr_specs[1]["features"]),
            ("gvhmr", gv_specs[1]["mesh"]),
        )
    }
    print("Validated the installed plan identities", flush=True)
    clip, crop_ids, clip_sha = clip_comparison(
        inputs.source,
        pinned["clip_reid_boxes"],
        (pt_clip, trt_clip),
        trt.people.runtime.clip_reid.batch_size,
    )
    print(f"CLIP-ReID {clip}", flush=True)
    pt_images, trt_images, hmr_sha = hmr2_features(
        HMR2FeaturesInput(inputs.source, inputs.selection),
        hmr_modules,
        hmr_specs,
        trt.people.runtime.hmr2.batch_size,
    )
    print("HMR2 completed the fixed crop batches", flush=True)
    projection = SmplCoco17Reconstructor(
        pt.people.body_models_dir, device=device, smpl_assets=pt.people.smpl_assets
    )
    # HMR2 emits feature tokens. Swap these tokens through one FP32 GVHMR.
    # Both GVHMR backends receive the same feature artifact from the smoke run.
    hmr_pt, hmr_trt, gv_pt = recover_bodies(
        gv_modules[0],
        gv_specs[0],
        projection,
        inputs,
        (pt_images, trt_images, inputs.features),
        include_features=True,
    )
    hmr2 = asdict(compare_bodies(hmr_pt, hmr_trt))
    print(f"HMR2 {hmr2}", flush=True)
    (gv_trt,) = recover_bodies(
        gv_modules[1], gv_specs[1], projection, inputs, (inputs.features,)
    )
    gv_pt = {key: replace(row, features=None) for key, row in gv_pt.items()}
    gvhmr = asdict(compare_bodies(gv_pt, gv_trt))
    if not gvhmr["passed"]:
        gvhmr["by_sequence"] = {
            key: asdict(compare_bodies({key: row}, {key: gv_trt[key]}))["metrics"]
            for key, row in gv_pt.items()
        }
    projection.unload()
    results = {"clip_reid": clip, "hmr2": hmr2, "gvhmr": gvhmr}
    report = {
        "status": "passed"
        if all(row["passed"] for row in results.values())
        else "parity_failed",
        "tested_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "pytorch_version": torch.__version__,
        "opencv_version": cv2.__version__,
        "batch_sizes": {
            "clip": trt.people.runtime.clip_reid.batch_size,
            "hmr2": trt.people.runtime.hmr2.batch_size,
            "gvhmr": gvhmr_batch,
        },
        "input_config_sha256": sha256_file(args.pinned_inputs),
        "script_sha256": sha256_file(Path(__file__)),
        "clip_reid": {"crop_ids": crop_ids, "crop_tensor_sha256": clip_sha},
        "body": {
            "sequences": {key: list(row.frame_ids) for key, row in gv_pt.items()},
            "hmr2_crop_stream_sha256": hmr_sha,
            "hmr2_body_decoder": "GVHMR PT32 and SMPL-X COCO-17 on both arms",
            "gvhmr_features": "same pinned smoke run features for both arms",
            "gvhmr_joint_decoder": "SMPL-X COCO-17 from camera-space body parameters",
        },
        "engines": engines,
        "results": results,
        "elapsed_seconds": perf_counter() - started,
    }
    write_json_atomic(args.receipt, report)
    print(f"GVHMR {gvhmr}", flush=True)
    print(
        f"{report['status']}, {report['elapsed_seconds']:.2f}s, {args.receipt}",
        flush=True,
    )
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    with torch.no_grad():
        main()
