"""Measure the host work of player association with CPU PyTorch CLIP-ReID."""

from __future__ import annotations

import argparse
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch
from run import (
    CONDITION,
    REPO,
    artifact,
    cpu_only,
    head,
    process_component,
    runtime,
    snapshot,
    source_of,
    timed,
)

from src.submodules.configuration import BackendConfig, BatchedRuntimeConfig
from src.tasks.player_association.appearance.encoders import (
    CLIP_REID_PROFILE,
    ClipReIDEncoder,
)
from src.tasks.player_association.appearance.sampling import CropSamplingConfig
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationOutput,
)
from src.tennis_scene.pipeline.components.court.court_side import CourtSideOutput
from src.tennis_scene.pipeline.components.people.identity import (
    PlayerAssociationModule,
    PlayerIdentitiesOutput,
)
from src.tennis_scene.pipeline.components.people.player_selection import (
    PlayerSelectionOutput,
)
from src.tennis_scene.pipeline.contracts import AssemblyContext
from src.tennis_scene.pipeline.input_assembly.reconstruction import (
    PlayerAssociationInputAssembler,
)
from src.tennis_scene.pipeline.runtime.errors import ReconstructionUnavailable
from src.tennis_scene.pipeline.runtime.model_resources import appearance_model
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.utils.inference_recording import InferenceRecorder, recording_context
from src.utils.io import json_value, write_json_atomic

CLOCKS = ("wall_s", "thread_cpu_s", "process_cpu_s")


def cpu_encoder(cfg: PipelineRuntimeConfig):
    appearance = cfg.player_association.appearance
    checkpoint = cfg.association_encoder_weights
    if (
        appearance is None
        or appearance.encoder != CLIP_REID_PROFILE
        or checkpoint is None
    ):
        raise ValueError(
            "The saved association condition requires the configured CLIP-ReID checkpoint"
        )
    clip = BatchedRuntimeConfig(
        batch_size=cfg.people.runtime.clip_reid.batch_size,
        backend=BackendConfig(precision="fp32", engines=()),
    )
    return appearance_model(
        appearance.encoder,
        checkpoint,
        "cpu",
        partial(ClipReIDEncoder, appearance.encoder, checkpoint, "cpu"),
        clip=clip,
    )


def summarize_spans(
    events: list[dict[str, Any]], compute: dict[str, float]
) -> dict[str, Any]:
    inference = [
        event
        for event in events
        if event["stage"] == "inference"
        and event["attributes"].get("model") == "CLIP-ReID"
    ]
    if not inference:
        raise ValueError("The CLIP-ReID replay did not reach its inference spans")
    ordered = sorted(inference, key=lambda event: event["start_ns"])
    if any(before["end_ns"] > after["start_ns"] for before, after in pairwise(ordered)):
        raise ValueError(
            "Overlapping CLIP forwards cannot be subtracted as independent times"
        )

    def totals(spans: list[dict[str, Any]]) -> dict[str, float]:
        return {
            "wall_s": sum(event["end_ns"] - event["start_ns"] for event in spans) / 1e9,
            "thread_cpu_s": sum(event["thread_cpu_ns"] for event in spans) / 1e9,
            "process_cpu_s": sum(event["process_cpu_ns"] for event in spans) / 1e9,
        }

    forward = totals(ordered)
    stages: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        if event["stage"] != "measurement":
            key = f"{event['stage']}/{event['attributes'].get('operation', event['attributes'].get('model', 'all'))}"
            stages.setdefault(key, []).append(event)
    host = {clock: compute[clock] - forward[clock] for clock in CLOCKS}
    if min(host.values()) < 0:
        raise ValueError("Inference span time exceeds the enclosing CPU replay")
    return {
        "forward": forward,
        "host_without_forward": host,
        "batches": [event["attributes"]["batch_shape"] for event in ordered],
        "inference_crops": sum(event["attributes"]["batch_items"] for event in ordered),
        "inclusive_spans": {
            name: totals(spans) for name, spans in sorted(stages.items())
        },
    }


def measure(i2363: Path, output: Path, clip: str) -> None:
    revision = head()
    cfg, _ = runtime(i2363, output)
    if cfg.reuse_clip_embeddings:
        raise ValueError("Primary replay requires the i2363 recrop path")
    saved, _ = snapshot(i2363, clip)
    source = source_of(saved)
    spec = cpu_encoder(cfg)
    component = PlayerAssociationModule(
        source.camera_ids,
        cfg.player_association,
        sampling=CropSamplingConfig(),
        encoder=spec,
        device="cpu",
        enabled=True,
        reuse_clip_embeddings=False,
        feature_config=cfg.tracking.features,
    )
    row: dict[str, Any] = {}
    ports = {
        "calibration": ("court_calibration", CourtCalibrationOutput),
        "side": ("court_side", CourtSideOutput),
        **{
            f"tracks_{camera}": (f"player_selection/{camera}", PlayerSelectionOutput)
            for camera in source.camera_ids
        },
    }
    data = {}
    for port, (key, value_type) in ports.items():
        contract = component.io.inputs[port]
        data[port] = timed(
            row,
            f"load:{port}",
            artifact,
            saved,
            key,
            contract.schema,
            contract.version,
            value_type,
        )
    inputs = timed(
        row,
        "input_assembly",
        PlayerAssociationInputAssembler().assemble,
        AssemblyContext(source),
        data,
    )
    reference = artifact(
        saved,
        component.io.name,
        component.io.output_schema,
        component.io.version,
        PlayerIdentitiesOutput,
    )

    def solve() -> PlayerIdentitiesOutput | ReconstructionUnavailable:
        try:
            return process_component(component, inputs)
        except ReconstructionUnavailable as error:
            return error

    output.mkdir(parents=True)
    with (
        InferenceRecorder(output / "recording.json") as recorder,
        recording_context(clip_id=clip, node=component.io.name),
    ):
        result = timed(row, "compute", solve)
    split = summarize_spans(recorder.events, row["compute"])
    if isinstance(result, ReconstructionUnavailable):
        diagnostics = result.diagnostics
        parity = {
            "status": "cpu_assignment_undecided",
            "reason": result.reason,
            "message": str(result),
        }
    else:
        diagnostics = result.diagnostics
        same_axes = (
            reference.camera_ids == result.camera_ids
            and np.array_equal(reference.local_track_ids, result.local_track_ids)
            and reference.player_ids.shape == result.player_ids.shape
        )
        parity = {
            "status": "compared",
            "same_axes": same_axes,
            "player_ids_equal": same_axes
            and np.array_equal(reference.player_ids, result.player_ids),
            "player_id_values_changed": int(
                np.count_nonzero(reference.player_ids != result.player_ids)
            )
            if same_axes
            else None,
        }
        store = ClipStore(output / "store", json_value(source), memory_entries=0)
        published = timed(
            row,
            "store_publish",
            store.publish,
            component.io.name,
            result,
            ArtifactCodec(PlayerIdentitiesOutput),
            schema=component.io.output_schema,
            version=component.io.version,
            identity={
                "replay": CONDITION["main_commit"],
                "encoder": "pytorch-cpu-fp32",
                "inputs": {
                    port: saved.references[name] for port, (name, _) in ports.items()
                },
            },
            dependencies={},
            provenance={"origin": "cpu_replay"},
        )
        parity["artifact_id"] = published.artifact_id
    appearance = diagnostics["appearance"]
    if (
        appearance["reused_samples"]
        or appearance["recomputed_samples"] != split["inference_crops"]
    ):
        raise ValueError("Observed CLIP forwards disagree with the recrop diagnostics")
    write_json_atomic(
        output / "result.json",
        {
            "main_commit": CONDITION["main_commit"],
            "head": revision,
            "clip": clip,
            "cuda_visible_devices": "",
            "cuda_initialized": torch.cuda.is_initialized(),
            "threads": CONDITION["threads"],
            "encoder": {
                "device": spec.device,
                "backend": "pytorch",
                "dtype": spec.dtype,
                "batch_size": spec.settings["batch_size"],
                "reuse_clip_embeddings": False,
            },
            "inputs": {
                port: saved.references[name] for port, (name, _) in ports.items()
            },
            "reference": saved.references[component.io.name],
            "timings": row,
            "split": split,
            "appearance": appearance,
            "parity": parity,
        },
    )
    print(
        f"{clip}: {split['inference_crops']} crops; "
        f"CPU forward {split['forward']['wall_s']:.3f}s; "
        f"remaining wall {split['host_without_forward']['wall_s']:.3f}s; {parity['status']}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i2363", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip", choices=CONDITION["clips"], required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    archive = args.i2363.resolve(strict=True)
    root = (REPO / "outputs").resolve(strict=True)
    if (
        output == root
        or not output.is_relative_to(root)
        or output.is_relative_to(archive)
    ):
        parser.error("Use a dedicated output under the worktree outputs directory")
    with cpu_only():
        measure(archive, output, args.clip)


if __name__ == "__main__":
    main()
