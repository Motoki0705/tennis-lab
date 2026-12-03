"""Measure current CPU components against the saved #2363 and #3113 artifacts."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time, thread_time
from typing import Any
from unittest.mock import patch

import psutil
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.multiview_scene.publication import (
    PUBLICATION as MULTIVIEW_PUBLICATION,
)
from src.tennis_scene.multiview_scene.publication import (
    open_legacy_store,
)
from src.tennis_scene.pipeline.components.body.body_placement import BodyPlacementModule
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.imports.external_ball_publication import (
    PUBLICATION as BALL_PUBLICATION,
)
from src.tennis_scene.pipeline.imports.external_ball_publication import (
    PublicationReceipt,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.recipes.standard import standard_definition
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceComponent,
    ModelSpec,
)
from src.tennis_scene.pipeline.runtime.model_assets import file_identity
from src.tennis_scene.pipeline.runtime.tensorrt_assets import TensorRTModel
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec, restore_type
from src.tennis_scene.pipeline.storage.scene_export import export_scene
from src.tennis_scene.pipeline.video_court.diagnostics import (
    DriftReference,
    load_video_drift,
)
from src.tennis_scene.pipeline.video_court.store import VideoCourtStore
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.io import json_value, write_json_atomic
from src.utils.models.tensorrt_artifacts import EngineBundle

BUNDLE = Path(__file__).resolve().parent
REPO = BUNDLE.parents[2]
I2363_BUNDLE = BUNDLE.with_name("run-i2363-trt-player-video")
CONDITION = json.loads((BUNDLE / "condition.json").read_text())
REFERENCE = json.loads((I2363_BUNDLE / "condition.json").read_text())
CPU_NODES = (
    "court_detection",
    "court_calibration",
    "person_tracking",
    "player_selection",
    "pose_estimation",
    "court_side",
    "player_association",
    "camera_alignment",
    "player_triangulation",
    "body_view_selection",
    "body_placement",
    "scene_assembly",
    "event_detection",
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def head() -> str:
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            CONDITION["main_commit"],
            "--",
            "src",
            "uv.lock",
            "third_party",
        ],
        cwd=REPO,
        check=True,
    )
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()


def no_cuda(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError(
        "A CPU-only replay attempted to initialize CUDA or borrow a GPU model"
    )


@contextmanager
def cpu_only(*, threads: str = CONDITION["threads"]["OMP_NUM_THREADS"]):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized():
        raise RuntimeError(
            "CPU replay requires CUDA_VISIBLE_DEVICES= and an uninitialized CUDA runtime"
        )
    actual = {key: os.environ.get(key) for key in CONDITION["threads"]}
    if set(actual.values()) != {threads}:
        raise RuntimeError(f"Unexpected CPU thread configuration: {actual}")
    with patch.object(torch.cuda, "_lazy_init", no_cuda):
        yield
        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA was initialized during CPU replay")


def snapshot(i2363: Path, clip: str) -> tuple[StoreReader, StoreReader]:
    """Resolve the touched publication generations without switching their pointers."""
    index = (
        i2363
        / "i2363-all-v1/inputs/dataset/videos"
        / Path(clip).parent
        / "clips"
        / Path(clip).name
    )
    index = index / "annotations/tennis_scene/scene.json"
    active = StoreReader(index)
    legacy = (
        open_legacy_store(active.root, "before-multiview")
        if MULTIVIEW_PUBLICATION in active.document
        else active
    )
    revision = legacy.document[BALL_PUBLICATION]
    receipt = PublicationReceipt.read(legacy.root, revision)
    if receipt.after.index() != legacy.document:
        raise ValueError(
            f"{clip}: imported ball publication does not match its frozen index"
        )
    player = StoreReader(index, document=receipt.before.index())
    if any(name.startswith("ball_") for name in player.references):
        raise ValueError(f"{clip}: expected the original player-only generation")
    active.assert_unchanged()
    return player, legacy


def source_of(store: StoreReader) -> ClipSource:
    source = restore_type(store.source, ClipSource)
    if (
        document_digest(source) != store.source_sha256
        or source.num_frames != CONDITION["clips"][source.clip_id]
    ):
        raise ValueError(f"Unexpected input source: {store.index_path}")
    return source


def artifact(
    store: StoreReader, name: str, schema: str, version: int, output_type: type
) -> Any:
    ref = store.references[name]
    if (ref["schema"], ref["version"]) != (schema, version):
        raise ValueError(f"{store.index_path}: {name} expected {schema} v{version}")
    descriptor = store.descriptor(name)
    return ArtifactCodec(output_type).load(
        descriptor["payload"], (store.root / ref["path"]).parent, descriptor["arrays"]
    )


def bind_saved_engine(
    self: TensorRTModel, root: Path, *, device: str, batch_size: int
) -> EngineBundle:
    """Verify the declarations that were used to generate the saved GPU features."""
    if device != "cuda:0":
        raise ValueError(f"Unexpected archived device: {device}")

    def digest(path: Path) -> str:
        return str(file_identity(path)["sha256"])

    bundle = EngineBundle.read(root, digest=digest).for_model(
        model=self.model,
        settings=self.settings,
        sources={name: digest(path) for name, path in self.assets.items()},
        inputs=self.inputs,
        outputs=self.outputs,
    )
    for name, profile in bundle.engine.profiles.items():
        if not self.fixed_batch:
            profile.require((self.batch_multiplier, *profile.optimum[1:]), tensor=name)
        profile.require(
            (self.batch_multiplier * batch_size, *profile.optimum[1:]), tensor=name
        )
    return bundle


def runtime(i2363: Path, output: Path):
    engines = read_json(I2363_BUNDLE / "qualification-v1.json")["engines"]
    if read_json(i2363 / "i2363-qualification-v1/engines.json") != engines:
        raise ValueError(
            "Archived TensorRT manifest differs from the #2363 qualification"
        )
    config_path = REPO / "src/tennis_scene/configs"
    overrides = [
        "device=cuda:0",
        "event_detection.method=rule",
        "court_kp.mode=video_shared",
        "court_kp.video_shared.action=load",
        "court_kp.video_shared.directory=i2363/court",
        "court_kp.video_shared.drift_directory=i2363/court-drift",
        f"court_kp.video_shared.dataset_id={REFERENCE['dataset_id']}",
        f"court_kp.video_shared.video_id={REFERENCE['video_id']}",
        f"court_kp.video_shared.artifact_digest={REFERENCE['court_digest']}",
        f"court_kp.video_shared.drift_digest={REFERENCE['court_drift_digest']}",
        "court_side.mode=clip",
        "court_side.evidence=player",
        "player_association.players_per_side=2",
        "player_identity_linking.enabled=false",
        "ball_detection.enabled=false",
        "ball_reconstruction.enabled=false",
        *(
            f"player_reconstruction.placement.{key}={value}"
            for key, value in CONDITION["placement"].items()
        ),
    ]
    for name, options in REFERENCE["models"].items():
        key = f"people_models.runtime.{options['pipeline_key']}"
        overrides += [
            f"{key}.backend=tensorrt",
            f"{key}.precision=fp16",
            f"{key}.batch_size={options['batch_size']}",
            f"{key}.engines=[{engines['directories'][name]}]",
        ]
    with initialize_config_dir(version_base="1.3", config_dir=str(config_path)):
        cfg = compose(config_name="pipeline", overrides=overrides)
    cfg.paths.project_root = str(REPO)
    cfg.paths.artifact_root = str(i2363.parent)
    cfg.paths.output_root = str(output)
    cfg.paths.cache_root = str(output / "cache")
    return PipelineRuntimeConfig.from_config(cfg, bind_inputs=False), OmegaConf.to_yaml(
        cfg, resolve=True
    )


def timed(result: dict[str, Any], name: str, function, *args, **kwargs):
    rss = psutil.Process().memory_info
    before_rss = rss().rss
    before_wall, before_thread, before_process = (
        perf_counter(),
        thread_time(),
        process_time(),
    )
    value = function(*args, **kwargs)
    result[name] = {
        "wall_s": perf_counter() - before_wall,
        "thread_cpu_s": thread_time() - before_thread,
        "process_cpu_s": process_time() - before_process,
        "rss_before_bytes": before_rss,
        "rss_after_bytes": rss().rss,
        "process_peak_rss_bytes": getrusage(RUSAGE_SELF).ru_maxrss * 1024,
    }
    return value


def cpu_placement(component: BodyPlacementModule) -> BodyPlacementModule:
    # Mirrors #3113's CPU placement entry while preserving the S1+B0 solver.
    component.models = replace(
        component.models, runtime=replace(component.models.runtime, device="cpu")
    )
    return component


def process_component(component: Any, inputs: Any) -> Any:
    if isinstance(component, InferenceComponent):
        from src.tennis_scene.pipeline.runtime.inference_runtime import InferenceRuntime

        def host_spec(spec: ModelSpec) -> ModelSpec:
            return spec if spec.device == "cpu" else replace(spec, factory=no_cuda)

        key = ("i3228", component.io.name)
        specs = {
            name: host_spec(spec) for name, spec in component.model_specs().items()
        }
        with InferenceRuntime({key: specs}) as runtime, runtime.node(key) as models:
            return component.process_with_models(inputs, models)
    return component.process(inputs)


def compare_saved(
    store: StoreReader, name: str, result: dict[str, Any]
) -> dict[str, Any]:
    if name not in store.references:
        return {"status": "no_historical_output"}
    saved = store.descriptor(name)
    before, after = saved["arrays"], result["arrays"]
    return {
        "status": "compared",
        "reference": store.references[name],
        "metadata_equal": saved["payload"] == result["payload"],
        "array_names_equal": set(before) == set(after),
        "arrays_changed": sorted(
            key for key in before.keys() & after.keys() if before[key] != after[key]
        ),
        "arrays_count": len(after),
    }


def replay_nodes(cfg: PipelineRuntimeConfig, source: ClipSource):
    assert cfg.video_court is not None and cfg.video_court.artifact_digest is not None
    assert cfg.video_court_drift is not None
    court = VideoCourtStore(cfg.video_court.directory).load(
        cfg.video_court.artifact_digest
    )
    court = load_video_drift(
        court,
        DriftReference(cfg.video_court_drift.directory, cfg.video_court_drift.digest),
    )
    with patch.object(TensorRTModel, "bind", bind_saved_engine):
        return standard_definition(
            cfg, source, code_identity=CONDITION["main_commit"], video_court=court
        )


def standard_replay(
    i2363: Path, output: Path, cfg: PipelineRuntimeConfig, clip: str, selected: set[str]
) -> dict[str, Any]:
    saved, _ = snapshot(i2363, clip)
    source = source_of(saved)
    rows: dict[str, Any] = {}
    plan = timed(rows, "recipe_declaration", replay_nodes, cfg, source)
    names = {node.name: node for node in plan}
    dest = ClipStore(output / clip, json_value(source), memory_entries=0)
    for name, node in names.items():
        if name.partition("/")[0] not in selected:
            continue
        row: dict[str, Any] = {}
        inputs = {}
        for port, producer in node.bindings.items():
            io = names[producer].io
            inputs[port] = timed(
                row,
                f"load:{port}",
                artifact,
                saved,
                producer,
                io.output_schema,
                io.version,
                io.output_type,
            )
        row["input_refs"] = {
            port: saved.references[producer] for port, producer in node.bindings.items()
        }
        assembled = timed(
            row, "input_assembly", node.assembler.assemble, node.context, inputs
        )
        if isinstance(node.component, BodyPlacementModule):
            cpu_placement(node.component)
        value = timed(row, "compute", process_component, node.component, assembled)
        node.validate_output(value)
        codec = ArtifactCodec(node.io.output_type)
        ref = timed(
            row,
            "store_publish",
            dest.publish,
            name,
            value,
            codec,
            schema=node.io.output_schema,
            version=node.io.version,
            identity={"replay": CONDITION["main_commit"], "inputs": row["input_refs"]},
            dependencies={},
            provenance={"origin": "cpu_replay"},
        )
        row["output_ref"] = json_value(ref)
        timed(row, "store_load", dest.load, ref, codec)
        row["parity"] = compare_saved(saved, name, dest.descriptor(ref))
        if name in {"scene_assembly", "event_detection"}:
            timed(row, "export", export_scene, dest, value, ref, node=name)
        rows[name] = row
        write_json_atomic(output / clip / "timing.json", rows)
        print(f"{clip} {name} {row['compute']['wall_s']:.3f}s", flush=True)
    return rows


def dataset_inventory(
    i2363: Path, v6: Path, clip_ids: tuple[str, ...]
) -> dict[str, Any]:
    rows = {}
    place = read_json(v6 / "place.json")
    if any(
        place["placement"][key] != value
        for key, value in CONDITION["placement"].items()
    ):
        raise ValueError(
            "The archived #3113 body store lacks the S1+B0 placement profile"
        )
    for clip in clip_ids:
        saved, legacy = snapshot(i2363, clip)
        source_of(saved)
        body = StoreReader(v6 / "bodies" / clip / "scene.json")
        names = {
            name: saved.references[name]
            for name in ("court_side", "player_triangulation", "gvhmr")
        }
        for name in names:
            saved.descriptor(name)
        for name in ("multiview_scene_inputs", "gvhmr", "body_placement"):
            body.descriptor(name)
        rows[clip] = {
            "source_sha256": saved.source_sha256,
            "person_only_refs": names,
            "adopted_ball_ref": legacy.references["ball_triangulation"],
            "body_refs": body.references,
        }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i2363", type=Path, required=True)
    parser.add_argument("--v6-work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip", action="append", choices=CONDITION["clips"])
    parser.add_argument("--node", action="append", choices=CPU_NODES)
    parser.add_argument("mode", choices=("inventory", "standard"))
    args = parser.parse_args()
    i2363 = args.i2363.resolve(strict=True)
    v6 = args.v6_work.resolve(strict=True)
    output = args.output.resolve()
    allowed = (REPO / "outputs").resolve(strict=True)
    if not output.is_relative_to(allowed) or output == allowed:
        parser.error("Use a dedicated subdirectory of worktree outputs")
    if any(
        output.is_relative_to(source) or source.is_relative_to(output)
        for source in (i2363, v6)
    ):
        parser.error("Use a scratch output separate from the archived inputs")
    selected = tuple(args.clip or sorted(CONDITION["clips"]))
    if len(set(selected)) != len(selected):
        parser.error("Clip selection must be unique")
    with cpu_only():
        revision = head()
        output.mkdir(parents=True)
        write_json_atomic(
            output / "environment.json",
            {
                "main_commit": CONDITION["main_commit"],
                "checkout_head": revision,
                "argv": subprocess.list2cmdline(os.sys.argv),
                "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                "cuda_initialized_at_start": torch.cuda.is_initialized(),
                "threads": CONDITION["threads"],
                "logical_cpus": len(os.sched_getaffinity(0)),
                "memory_bytes": psutil.virtual_memory().total,
                "cpu_load_at_start": os.getloadavg(),
            },
        )
        inventory = dataset_inventory(i2363, v6, selected)
        write_json_atomic(output / "inputs.json", inventory)
        if args.mode == "standard":
            cfg, yaml = runtime(i2363, output)
            (output / "pipeline.yaml").write_text(yaml)
            for clip in selected:
                standard_replay(i2363, output, cfg, clip, set(args.node or CPU_NODES))
        write_json_atomic(
            output / "done.json",
            {
                "cuda_initialized_at_end": torch.cuda.is_initialized(),
                "clip_ids": selected,
                "cpu_load_at_end": os.getloadavg(),
            },
        )


if __name__ == "__main__":
    main()
