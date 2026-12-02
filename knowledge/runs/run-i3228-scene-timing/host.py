"""Replay the real batch adapters with saved inputs and synthetic forward outputs."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from contextlib import closing
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
from multiview import pinned_body
from run import (
    BUNDLE,
    CONDITION,
    REFERENCE,
    REPO,
    artifact,
    cpu_only,
    head,
    read_json,
    replay_nodes,
    runtime,
    snapshot,
    source_of,
    timed,
)

from src.submodules.models.dino.architecture import DINO_NUM_CLASSES, DINO_NUM_QUERIES
from src.submodules.models.dino.person_detector import (
    COCO_PERSON_CLASS_ID,
    DinoPersonDetector,
)
from src.submodules.models.hmr2.feature_extractor import Hmr2FeatureExtractor
from src.submodules.models.vitpose.pose2d import ViTPosePose2D
from src.tasks.person_tracking.sequence import CLIP_ENCODER
from src.tasks.player_association.appearance.encoders import ClipReIDEncoder
from src.tennis_scene.pipeline.components.body.body_view_selection import (
    BodyViewSelectionOutput,
)
from src.tennis_scene.pipeline.runtime.batching import SourceMemory, WorkingMemory
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.inference_recording import InferenceRecorder, recording_context, span
from src.utils.io import write_json_atomic

MODELS = {
    "person_detection": "dino",
    "person_pose_features": "vitpose",
    "person_appearance_features": "clip",
    "hmr2_features": "hmr2",
}


class Detections(torch.nn.Module):
    def __init__(self, counts: np.ndarray) -> None:
        super().__init__()
        self.counts = iter(counts.tolist())
        self.boxes = torch.tensor([0.5, 0.5, 0.25, 0.25]).expand(1, DINO_NUM_QUERIES, 4)

    def forward(self, pixels: torch.Tensor) -> dict[str, torch.Tensor]:
        count = next(self.counts)
        if len(pixels) != 1 or not 0 <= count <= DINO_NUM_QUERIES:
            raise ValueError(
                "DINO replay requires the archived batch-1 detector shapes"
            )
        logits = torch.full((1, DINO_NUM_QUERIES, DINO_NUM_CLASSES), -10.0)
        logits[:, :count, COCO_PERSON_CLASS_ID] = 5.0
        return {"pred_logits": logits, "pred_boxes": self.boxes}


class SyntheticAssets:
    def recording_assets(self) -> dict[str, Path]:
        return {}


class ShapeOnlyDino(SyntheticAssets, DinoPersonDetector):
    def _load_impl(self) -> None:
        if not isinstance(self._model, Detections):
            raise ValueError("Synthetic DINO requires its per-frame output counts")


class ShapeRunner:
    def __init__(self, name: str, shape: tuple[int, ...], capacity: int) -> None:
        self.name = name
        generator = torch.Generator().manual_seed(3228)
        self.values = torch.rand((capacity, *shape), generator=generator)

    def __call__(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pixels = tensors["pixels"]
        if pixels.device.type != "cpu" or not 0 < len(pixels) <= len(self.values):
            raise ValueError("Unexpected device or batch shape in synthetic forward")
        return {self.name: self.values[: len(pixels)]}


class ShapeOnlyClip(ClipReIDEncoder):
    def __init__(self, batch_size: int) -> None:
        self.name = CLIP_ENCODER
        self.device = "cpu"
        self.input_size = (256, 128)
        self._runner = ShapeRunner("features", (1280,), batch_size)


class ShapeOnlyPose(SyntheticAssets, ViTPosePose2D):
    def _load_impl(self) -> None:
        self._runner = ShapeRunner(
            "heatmaps", (17, 64, 48), self.batch_size * (2 if self.flip_test else 1)
        )


class ShapeOnlyHmr(SyntheticAssets, Hmr2FeatureExtractor):
    def _load_impl(self) -> None:
        self._runner = ShapeRunner("features", (1024,), self.batch_size)


class BatchModel:
    """Provide exactly one synthetic model to the production adapter."""

    def __init__(self, alias: str, model: Any) -> None:
        self.alias = alias
        self.model = model

    def borrow(self, alias: str) -> Any:
        if alias != self.alias:
            raise ValueError(f"Unexpected model requested by adapter: {alias}")
        return self.model

    def identity(self, alias: str) -> str:
        self.borrow(alias)
        return "0" * 64


def synthetic_model(cfg, model, batch, reference):
    people = cfg.people
    if model == "dino":
        options = people.runtime.dino_detector
        if cfg.merge_duplicate_person_boxes or people.detector != "dino":
            raise ValueError(
                "This replay requires DINO with production duplicate merging disabled"
            )
        detector = ShapeOnlyDino(
            people.dino_checkpoint,
            people.dino_repository,
            device="cpu",
            confidence=options.confidence,
            short_side=options.short_side,
            max_long_side=options.max_long_side,
        )
        detector._model = Detections(np.diff(reference.frame_offsets))
        return detector
    if model == "vitpose":
        if people.pose != "vitpose-h":
            raise ValueError("Expected the production ViTPose adapter")
        pose = people.runtime.vitpose
        return ShapeOnlyPose(
            people.vitpose_checkpoint,
            device="cpu",
            flip_test=pose.flip_test,
            batch_size=batch,
            head_config=pose.head,
            show_progress=False,
        )
    if model == "clip":
        return ShapeOnlyClip(batch)
    return ShapeOnlyHmr(
        people.hmr2_checkpoint,
        device="cpu",
        batch_size=batch,
        mean_params_path=people.smpl_assets.hmr2_mean_params,
    )


def execute(adapter, models, clip, inputs, batch_size, budget):
    rows: Counter[int] = Counter()
    with span("preprocess", operation="open_batch"):
        source = adapter.open_batch(clip, inputs, models, budget)
    with closing(source.units):
        while True:
            with span("preprocess", operation="consume_input"):
                units = list(islice(source.units, batch_size))
            if not units:
                break
            if len({unit.compatibility for unit in units}) != 1:
                raise ValueError("Input batch mixes incompatible model shapes")
            cameras = {unit.address.camera_id for unit in units}
            with span(
                "batch_dispatch",
                operation="model_call",
                model=adapter.batch_model,
                batch_capacity=batch_size,
                batch_items=len(units),
                source_count=len(cameras),
                clip_count=1,
                queued_items=len(units),
                active_sources=1,
            ):
                output = adapter.infer_batch(units, models)
            with span("postprocess", operation="scatter"):
                for unit, result in zip(units, output, strict=True):
                    source.write(unit, result)
            rows[len(units)] += 1
    with span("postprocess", operation="finish"):
        result = source.finish()
    return result, rows


def clock_totals(events):
    rows: dict[str, Counter] = {}
    for event in events:
        stage, attributes = event["stage"], event["attributes"]
        if stage == "measurement":
            continue
        key = f"{stage}/{attributes.get('operation', 'all')}"
        row = rows.setdefault(key, Counter())
        row.update(
            count=1,
            wall_s=(event["end_ns"] - event["start_ns"]) / 1e9,
            thread_cpu_s=event["thread_cpu_ns"] / 1e9,
            process_cpu_s=event["process_cpu_ns"] / 1e9,
        )
    return rows


def compare_axis(model, actual, reference):
    if model == "dino":
        return np.array_equal(actual.frame_offsets, reference.frame_offsets)
    if model == "vitpose":
        return np.array_equal(actual.source_rows, reference.source_rows)
    if model == "clip":
        return np.array_equal(actual.appearance_valid, reference.appearance_valid)
    return [
        (body.person_id, body.camera_id, segment.source_frames.tolist())
        for body in actual.bodies
        for segment in body.segments
    ] == [
        (body.person_id, body.camera_id, segment.source_frames.tolist())
        for body in reference.bodies
        for segment in body.segments
    ]


def measure_model(cfg, clip, node, inputs, reference, model, path, budget_bytes):
    adapter = node.component.batch_adapter()
    if adapter is None or adapter.batch_model != model:
        raise ValueError(f"Unavailable production batch adapter: {node.name}")
    batch = REFERENCE["models"][model]["batch_size"]
    models = BatchModel(
        adapter.batch_alias, synthetic_model(cfg, model, batch, reference)
    )
    memory = WorkingMemory(budget_bytes)
    row: dict[str, Any] = {}
    with (
        torch.inference_mode(),
        InferenceRecorder(path, synchronize_cuda=False) as recorder,
        recording_context(clip_id=clip, node=node.name),
    ):
        actual, counts = timed(
            row,
            "replay",
            execute,
            adapter,
            models,
            clip,
            inputs,
            batch,
            SourceMemory(memory),
        )
    if not compare_axis(model, actual, reference):
        raise ValueError(f"Saved workload axes differ for {clip}/{node.name}")
    return {
        **row,
        "batch_counts": dict(counts),
        "items": sum(length * count for length, count in counts.items()),
        "inclusive_spans": clock_totals(recorder.events),
        "source_reservation_peak_bytes": memory.peak,
    }


def measure_clip(args, cfg, clip, budget_bytes):
    saved, _ = snapshot(args.i2363, clip)
    source = source_of(saved)
    nodes = {node.name: node for node in replay_nodes(cfg, source)}
    target = args.output / clip
    target.mkdir(parents=True)
    rows: dict[str, Any] = {}
    for name, node in nodes.items():
        model = MODELS.get(name.split("/")[0])
        if model is None or (
            args.camera and node.context.camera_id not in (None, args.camera)
        ):
            continue
        ports = {
            port: artifact(
                saved,
                key,
                nodes[key].io.output_schema,
                nodes[key].io.version,
                nodes[key].io.output_type,
            )
            for port, key in node.bindings.items()
        }
        reference = artifact(
            saved, name, node.io.output_schema, node.io.version, node.io.output_type
        )
        inputs = node.assembler.assemble(node.context, ports)
        rows[name] = measure_model(
            cfg,
            clip,
            node,
            inputs,
            reference,
            model,
            target / f"{name.replace('/', '-')}.json",
            budget_bytes,
        )
        rows[name]["input_refs"] = {
            key: saved.references[key] for key in node.bindings.values()
        }
        rows[name]["reference"] = saved.references[name]
        print(f"{clip} {name} {rows[name]['items']} items", flush=True)
        write_json_atomic(target / "timing.json", rows)
    if args.multiview:
        name = "hmr2_features"
        node = nodes[name]
        prepared = StoreReader(args.multiview / clip / "prepare/scene.json")
        archived = pinned_body(
            args.v6_work, clip, read_json(args.v6_work / "place.json")
        )
        selection = artifact(
            prepared,
            "body_view_selection",
            "body_view_selection",
            1,
            BodyViewSelectionOutput,
        )
        reference = artifact(
            archived, name, node.io.output_schema, node.io.version, node.io.output_type
        )
        inputs = node.assembler.assemble(node.context, {"selection": selection})
        rows[f"multiview/{name}"] = measure_model(
            cfg,
            clip,
            node,
            inputs,
            reference,
            "hmr2",
            target / "multiview-hmr2.json",
            budget_bytes,
        )
        rows[f"multiview/{name}"]["input_refs"] = {
            "body_view_selection": prepared.references["body_view_selection"]
        }
        rows[f"multiview/{name}"]["reference"] = archived.references[name]
        write_json_atomic(target / "timing.json", rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i2363", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--multiview", type=Path)
    parser.add_argument("--v6-work", type=Path)
    parser.add_argument("--clip", action="append", choices=CONDITION["clips"])
    parser.add_argument("--camera", choices=("cam0", "cam1", "cam2", "cam3"))
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((REPO / "outputs").resolve()):
        parser.error("Use a new scratch directory under worktree outputs")
    if bool(args.multiview) != bool(args.v6_work):
        parser.error(
            "Multiview replay requires both archived placement and the prepared input"
        )
    with cpu_only():
        revision = head()
        args.output.mkdir(parents=True)
        estimates = read_json(BUNDLE / "gpu-estimates.json")["clips"]
        cfg, _ = runtime(args.i2363, args.output)
        clips = args.clip or sorted(CONDITION["clips"])
        load = os.getloadavg()
        for clip in clips:
            rows = measure_clip(args, cfg, clip, 3 * 1024**3)
            if args.camera is None:
                names = {
                    **MODELS,
                    "person_appearance_features": "clip_observation",
                    "multiview/hmr2_features": "multiview_hmr2",
                }
                totals: Counter[str] = Counter()
                for name, row in rows.items():
                    stage = (
                        name
                        if name.startswith("multiview/")
                        else name.partition("/")[0]
                    )
                    totals[names[stage]] += row["items"]
                if any(
                    estimates[clip][name]["items"] != count
                    for name, count in totals.items()
                ):
                    raise ValueError(
                        f"CPU replay work differs from the archived GPU work counts: {clip}: {totals}"
                    )
        write_json_atomic(
            args.output / "done.json",
            {
                "head": revision,
                "main_commit": CONDITION["main_commit"],
                "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                "cuda_initialized": torch.cuda.is_initialized(),
                "threads": CONDITION["threads"],
                "clips": clips,
                "camera": args.camera,
                "production_simulation": "real adapters and videos, synthetic outputs in the archived shapes",
                "cpu_load_at_start": load,
                "cpu_load_at_end": os.getloadavg(),
                "argv": os.sys.argv,
            },
        )


if __name__ == "__main__":
    main()
