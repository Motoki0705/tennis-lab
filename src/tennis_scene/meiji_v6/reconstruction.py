"""Run the T2 tracking and multiview body stages in the benchmark work store."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import asdict, fields, replace
from inspect import getsource
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from src.tennis_scene.meiji_v6.inputs import (
    PROGRESS_SHA256,
    V5_MANIFEST_SHA256,
    FileChecks,
    FixedClip,
    FixedInputs,
    PinnedArtifact,
    sha256_file,
)
from src.tennis_scene.motion_alignment.configuration import PLACEMENT_SCHEMA
from src.tennis_scene.motion_alignment.temporal import TemporalPlacementConfig
from src.tennis_scene.multiview_scene.configuration import MultiviewSceneConfig
from src.tennis_scene.multiview_scene.inputs import (
    INPUT_NODE,
    RECIPE,
    FrozenInputs,
    assemble_players,
)
from src.tennis_scene.multiview_scene.recipe import (
    CheckedViews,
    FrozenInput,
    PlacementInputs,
    PreparedClip,
    SceneInputs,
    TrackedScene,
    ViewInputs,
    adapter_settings,
    body_placement_bindings,
    prepare_store,
)
from src.tennis_scene.multiview_tracking.reprojection_inputs import (
    load_reprojection_views,
)
from src.tennis_scene.multiview_tracking.schema import NODE as TRACK_NODE
from src.tennis_scene.multiview_tracking.schema import PoseTracks, TrackingConfig
from src.tennis_scene.multiview_tracking.storage import publish_tracks
from src.tennis_scene.multiview_tracking.tracking import track_with_diagnostics
from src.tennis_scene.pipeline.components.body.body_placement import BodyPlacementModule
from src.tennis_scene.pipeline.components.body.body_view_selection import (
    BodyViewSelectionModule,
)
from src.tennis_scene.pipeline.components.body.gvhmr import GVHMRModule
from src.tennis_scene.pipeline.components.body.hmr2_features import (
    HMR2FeaturesInput,
    HMR2FeaturesModule,
    HMR2FeaturesOutput,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.pipeline.contracts import (
    AssemblyContext,
    ClipSource,
    Component,
    InputAssembler,
    InputPort,
)
from src.tennis_scene.pipeline.input_assembly.body import (
    GVHMRInputAssembler,
    HMR2FeaturesInputAssembler,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import (
    source_commit,
    source_digests,
)
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ComponentNode,
    ExecutionPlan,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceComponent,
    ModelBorrower,
    model_identities,
)
from src.tennis_scene.pipeline.runtime.model_assets import file_identity
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.scene_index import indexed_scene_path
from src.tennis_scene.schema import SceneResult
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.inference_recording import InferenceRecorder, recording_context, span
from src.utils.io import json_value, write_json_atomic
from src.utils.paths import PROJECT_ROOT

PLAYERS_PER_SIDE = 2
TRACKING = TrackingConfig(PLAYERS_PER_SIDE)
VIEWS = "body_view_selection"
HMR2 = "hmr2_features"
GVHMR = "gvhmr"
PLACEMENT = "body_placement"
ASSEMBLY = "scene_assembly"
ASSEMBLY_RECEIPT = Path("body-build.json")
PRECOMPUTE_NODES = (INPUT_NODE, VIEWS, HMR2, GVHMR)
SCENE_NODES = (*PRECOMPUTE_NODES, PLACEMENT, ASSEMBLY)
BODY_BINDINGS = {
    **body_placement_bindings(),
    ASSEMBLY: {"tracked": INPUT_NODE, "placement": PLACEMENT},
}

CANDIDATE_PROFILES: dict[str, Mapping[str, object]] = {}
CONFIRMED_PROFILES: dict[str, Mapping[str, object]] = {
    "s1-b0": {
        "max_nfev": 800,
        "orientation_mode": "correction_yaw",
        "solver_method": "whole",
    },
}


def placement_overrides(profile: str, *, publish: bool) -> Mapping[str, object]:
    choices = (
        CONFIRMED_PROFILES if publish else {**CANDIDATE_PROFILES, **CONFIRMED_PROFILES}
    )
    if profile not in choices:
        if publish:
            raise ValueError(
                f"Publication requires a confirmed placement profile: {profile!r}"
            )
        raise ValueError(f"Unknown placement profile: {profile!r}")
    return choices[profile]


def configure_body(
    saved_yaml: str, overrides: Mapping[str, object]
) -> MultiviewSceneConfig:
    """Apply explicit placement values without changing the earlier stages."""
    config = MultiviewSceneConfig.from_batch_yaml(saved_yaml)
    values = PLACEMENT_SCHEMA.validate({**asdict(config.player_placement), **overrides})
    return replace(config, player_placement=TemporalPlacementConfig(**values))


def body_source_files(source: Path) -> dict[str, str]:
    """Keep reconstruction code in the key and exclude release, analysis and audit declarations."""
    consumer_paths = (
        "tasks/event_vlm/",
        "tennis_scene/meiji_v6/",
        "tennis_scene/player_identity/",
        "tennis_scene/analytics/",
        "tennis_scene/evaluation/",
        "tennis_scene/pipeline/components/events/",
        "tennis_scene/pipeline/imports/",
    )
    consumer_files = {
        "tennis_scene/scripts/build_meiji_tracking_identity.py",
        "utils/configuration/inventory.py",
    }
    return {
        name: digest
        for name, digest in source_digests(source).items()
        if not name.startswith(consumer_paths) and name not in consumer_files
    }


def body_implementations(source: Path) -> dict[str, str]:
    """Bind shared helpers and the code that supplies each stage's inputs."""
    functions = {
        INPUT_NODE: (
            _bind_players,
            _input_pins,
            _input_node,
            prepare_store,
            adapter_settings,
            FrozenInput,
        ),
        VIEWS: (_view_node, CheckedViews, ViewInputs),
        HMR2: (
            _hmr2_node,
            PinnedHMR2,
            _verify_video_inputs,
            FileChecks,
            HMR2FeaturesInputAssembler,
        ),
        GVHMR: (_gvhmr_node, GVHMRInputAssembler),
        PLACEMENT: (_placement_node, _cpu_placement, PlacementInputs),
        ASSEMBLY: (_scene_node, TrackedScene, SceneInputs),
    }
    dedicated = {
        INPUT_NODE: ("tennis_scene/multiview_scene/inputs.py",),
        VIEWS: ("tennis_scene/pipeline/components/body/body_view_selection.py",),
        HMR2: ("tennis_scene/pipeline/components/body/hmr2_features.py",),
        GVHMR: ("tennis_scene/pipeline/components/body/gvhmr.py",),
        PLACEMENT: (
            "tennis_scene/motion_alignment/",
            "tennis_scene/pipeline/components/body/body_placement.py",
            "tennis_scene/pipeline/components/body/reconstruction.py",
        ),
        ASSEMBLY: (
            "tennis_scene/pipeline/components/scene/",
            "tennis_scene/pipeline/input_assembly/scene.py",
            "tennis_scene/pipeline/storage/scene_export.py",
        ),
    }
    split_files = (
        "tennis_scene/multiview_scene/recipe.py",
        "tennis_scene/pipeline/input_assembly/body.py",
    )
    sources = body_source_files(source)
    staged = {
        node: {
            name: digest
            for name, digest in sources.items()
            if name.startswith(prefixes)
        }
        for node, prefixes in dedicated.items()
    }
    shared = {
        name: digest
        for name, digest in sources.items()
        if name not in split_files
        and not any(name in files for files in staged.values())
    }
    return {
        node: document_digest(
            {
                "shared": shared,
                "sources": staged[node],
                "builder": {
                    function.__qualname__: getsource(function)
                    for function in (*members, _node)
                },
            }
        )
        for node, members in functions.items()
    }


def work_path(work: Path, relative: Path | str) -> Path:
    path = work / relative
    if not path.is_relative_to(work) or path.resolve() != path:
        raise ValueError(f"Work path escapes the reconstruction store: {path}")
    return path


def _build_tracking(clip: FixedClip, root: Path) -> None:
    candidates = clip.candidates()
    views = load_reprojection_views(
        clip.observations,
        clip.source,
        candidates,
        clip.candidate.descriptor["provenance"],
    )
    tracks, diagnostics = track_with_diagnostics(
        candidates,
        fps=clip.source.fps,
        config=TRACKING,
        views=views,
    )
    if diagnostics is None or diagnostics.reassignment is None:
        raise ValueError(f"{clip.key}: tracking did not run the T2 reassignment")
    publish_tracks(
        root,
        clip.source,
        ArtifactRef(**clip.candidate.reference),
        TRACKING,
        tracks,
        diagnostics,
    )


def _recorded_reference(
    work: Path, root: Path, record: dict[str, Any]
) -> dict[str, Any]:
    reference = {field.name: record[field.name] for field in fields(ArtifactRef)}
    reference["path"] = work_path(work, reference["path"]).relative_to(root).as_posix()
    return reference


def verified_track(
    clip: FixedClip,
    root: Path,
    checks: FileChecks,
    *,
    expected: Mapping[str, Any] | None = None,
) -> PinnedArtifact:
    store = StoreReader(root / "scene.json")
    ref = store.references[TRACK_NODE]
    if expected is not None and ref != expected:
        raise ValueError(
            f"{clip.key}: tracking reference differs from the recorded body build"
        )
    if ref["artifact_id"] == clip.pins["tracking"]["artifact_id"]:
        raise ValueError(f"{clip.key}: the old v5 tracking artifact cannot be adopted")
    if store.source_sha256 != clip.pins["source_sha256"]:
        raise ValueError(f"{clip.key}: tracking source differs from the fixed clip")
    track = PinnedArtifact.read(
        root, ref, store.source_sha256, nodes=(TRACK_NODE,), checks=checks
    )
    provenance = track.descriptor["provenance"]
    if (
        provenance["frame_pose_candidates"] != clip.candidate.reference
        or track.descriptor["identity"]["implementation"]
        != document_digest(
            source_digests(PROJECT_ROOT / "src/tennis_scene/multiview_tracking")
        )
        or provenance["config"] != json_value(TRACKING)
        or provenance.get("observation_reassignment", {}).get("reprojection_evidence")
        != "provided"
        or "appearance" in provenance
    ):
        raise ValueError(
            f"{clip.key}: tracking does not use the pinned candidates and current T2 implementation/settings"
        )
    return track


def _input_pins(clip: FixedClip, track: PinnedArtifact) -> dict[str, Any]:
    return {**clip.pins, "tracking": track.reference, "meiji_v6_binding_version": 1}


def _bind_players(
    clip: FixedClip,
    track: PinnedArtifact,
    config: MultiviewSceneConfig,
) -> FrozenInputs:
    def read_observation(node: str) -> PinnedArtifact:
        return PinnedArtifact.read(
            clip.observations,
            clip.pins["observations"][node],
            clip.pins["source_sha256"],
            nodes=(node,),
        )

    old = clip.frozen.load(FrozenInputs)
    tracks = track.load(PoseTracks)
    detections = tuple(
        read_observation(f"person_detection/{cam}").load(PersonDetectionOutput)
        for cam in clip.source.camera_ids
    )
    poses = tuple(
        read_observation(f"person_pose_features/{cam}").load(PersonPoseFeaturesOutput)
        for cam in clip.source.camera_ids
    )
    people = assemble_players(
        clip.source,
        tracks,
        clip.candidates(),
        detections,
        poses,
        players_per_side=PLAYERS_PER_SIDE,
        threshold=config.human_vis_threshold,
        crops=config.crops,
    )
    return replace(old, people=people, pins=_input_pins(clip, track))


def verify_body_lineage(
    store: StoreReader,
    expected_pins: Mapping[str, Any],
    implementations: Mapping[str, str],
    nodes: tuple[str, ...],
    *,
    checks: FileChecks,
    expected: Mapping[str, Any] | None = None,
) -> dict[str, PinnedArtifact]:
    """Every adopted body artifact must follow the new tracking import."""
    artifacts: dict[str, PinnedArtifact] = {}
    for node in nodes:
        if node not in store.references:
            raise ValueError(f"Missing required body component: {node}")
        if (
            expected is not None
            and node in expected
            and store.references[node] != expected[node]
        ):
            raise ValueError(f"{node} reference differs from the recorded body cache")
        artifact = PinnedArtifact.read(
            store.root,
            store.references[node],
            store.source_sha256,
            nodes=(node,),
            checks=checks,
        )
        descriptor = artifact.descriptor
        deps = {
            port: artifacts[producer].reference
            for port, producer in BODY_BINDINGS[node].items()
        }
        if descriptor["dependencies"] != deps:
            raise ValueError(f"{node} dependencies do not follow the new T2 lineage")
        identity = descriptor["identity"]
        if node == INPUT_NODE:
            if (
                descriptor["provenance"].get("origin") != "import"
                or identity.get("pins") != expected_pins
                or descriptor["payload"].get("pins") != expected_pins
                or identity.get("adapter_settings", {}).get("implementation")
                != implementations[node]
            ):
                raise ValueError(
                    "Body inputs do not use the expected T2 tracking and adapter. Run prepare."
                )
        elif (
            descriptor["provenance"].get("origin") != "component"
            or identity.get("implementation") != implementations[node]
            or identity.get("dependencies") != deps
        ):
            raise ValueError(
                f"{node} implementation or execution lineage has changed. Rerun its producing stage."
            )
        artifacts[node] = artifact
    return artifacts


def body_store(work: Path, clip: FixedClip) -> Path:
    return work_path(work, Path("bodies") / clip.key)


def track_store(work: Path, clip: FixedClip) -> Path:
    return work_path(work, Path("tracking") / clip.key)


def _load_prepared(
    clip: FixedClip,
    root: Path,
    track: PinnedArtifact,
    implementations: Mapping[str, str],
    checks: FileChecks,
    *,
    required: tuple[str, ...],
    expected: Mapping[str, Any] | None = None,
) -> tuple[PreparedClip, dict[str, PinnedArtifact]]:
    store = StoreReader(root / "scene.json")
    pins = _input_pins(clip, track)
    if store.source_sha256 != pins["source_sha256"]:
        raise ValueError(f"{clip.key}: body inputs belong to a different source clip")
    adopted = tuple(node for node in SCENE_NODES if node in store.references)
    if adopted != SCENE_NODES[: len(adopted)] or set(store.references) != set(adopted):
        raise ValueError(
            f"{clip.key}: body store contains an incomplete or foreign component lineage"
        )
    if expected is not None and not expected.keys() <= store.references.keys():
        raise ValueError(f"{clip.key}: missing recorded GPU body components")
    artifacts = verify_body_lineage(
        store, pins, implementations, required, checks=checks, expected=expected
    )
    inputs = artifacts[INPUT_NODE].load(FrozenInputs)
    prepared = PreparedClip(
        clip.source,
        ClipStore(root, store.source, memory_entries=0),
        ArtifactRef(**artifacts[INPUT_NODE].reference),
        pins,
        inputs.people.sides,
        clip.index,
    )
    return prepared, artifacts


def _has_component(root: Path, node: str) -> bool:
    index = root / "scene.json"
    return index.exists() and node in StoreReader(index).references


def _cpu_placement(
    prepared: PreparedClip, config: MultiviewSceneConfig
) -> BodyPlacementModule:
    models = replace(
        config.people, runtime=replace(config.people.runtime, device="cpu")
    )
    component = BodyPlacementModule(
        prepared.source.camera_ids,
        models,
        config.player_placement,
        reprojection_px=config.player_reprojection_px,
    )
    component.io = replace(
        component.io,
        inputs={
            "tracked": InputPort(INPUT_NODE),
            "recovered": InputPort("body_parameters", 2),
        },
    )
    return component


def _verify_video_inputs(source: ClipSource) -> None:
    checks = FileChecks()
    for video in source.videos:
        checks.check(video.path, video.sha256)


class PinnedHMR2(HMR2FeaturesModule):
    def process_with_models(
        self, inputs: HMR2FeaturesInput, models: ModelBorrower
    ) -> HMR2FeaturesOutput:
        _verify_video_inputs(inputs.source)
        result = super().process_with_models(inputs, models)
        _verify_video_inputs(inputs.source)
        return result

    def batch_adapter(self) -> None:
        # Keep both checks around the entire decoder and inference lifetime.
        return None


def _input_node(
    clip: PreparedClip, config: MultiviewSceneConfig, implementation: str
) -> ComponentNode:
    component = FrozenInput()
    return ComponentNode(
        INPUT_NODE,
        component,
        component.io,
        ViewInputs(),
        {},
        AssemblyContext(clip.source),
        {},
        implementation,
        source="load",
        required_import_identity={
            "recipe": RECIPE,
            "pins": clip.pins,
            "adapter_settings": adapter_settings(config, implementation),
        },
    )


def _node(
    clip: PreparedClip,
    component: Component[Any, Any],
    assembler: InputAssembler[Any],
    implementation: str,
    settings: Mapping[str, Any],
    *,
    after: tuple[str, ...] = (),
    cached_settings: Mapping[str, Any] | None = None,
) -> ComponentNode:
    name = component.io.name
    if cached_settings is None:
        specs = (
            component.model_specs() if isinstance(component, InferenceComponent) else {}
        )
        settings = json_value(
            {
                **settings,
                "recipe": RECIPE,
                "models": model_identities(specs, file_identity),
            }
        )
    else:
        settings = cached_settings
    return ComponentNode(
        name,
        component,
        component.io,
        assembler,
        BODY_BINDINGS[name],
        AssemblyContext(clip.source),
        settings,
        implementation,
        source="load" if cached_settings is not None else "execute",
        after_components=after,
        component_origin_only=True,
    )


def _view_node(
    clip: PreparedClip, config: MultiviewSceneConfig, implementation: str
) -> ComponentNode:
    view_type = (
        BodyViewSelectionModule if "missing_player_slots" in clip.pins else CheckedViews
    )
    views = view_type(clip.source.camera_ids, max_frames=config.sampling_max_frames)
    views.io = replace(views.io, inputs={"tracked": InputPort(INPUT_NODE)})
    return _node(
        clip,
        views,
        ViewInputs(),
        implementation,
        {"max_frames": config.sampling_max_frames},
    )


def _hmr2_node(
    clip: PreparedClip,
    config: MultiviewSceneConfig,
    implementation: str,
    cached_settings: Mapping[str, Any] | None,
) -> ComponentNode:
    return _node(
        clip,
        PinnedHMR2(config.people),
        HMR2FeaturesInputAssembler(),
        implementation,
        {},
        cached_settings=cached_settings,
    )


def _gvhmr_node(
    clip: PreparedClip,
    config: MultiviewSceneConfig,
    implementation: str,
    cached_settings: Mapping[str, Any] | None,
) -> ComponentNode:
    return _node(
        clip,
        GVHMRModule(config.people),
        GVHMRInputAssembler(),
        implementation,
        {},
        after=(HMR2,),
        cached_settings=cached_settings,
    )


def _placement_node(
    clip: PreparedClip, config: MultiviewSceneConfig, implementation: str
) -> ComponentNode:
    return _node(
        clip,
        _cpu_placement(clip, config),
        PlacementInputs(),
        implementation,
        {
            "placement": config.player_placement,
            "reprojection_px": config.player_reprojection_px,
        },
        after=(GVHMR,),
    )


def _scene_node(clip: PreparedClip, implementation: str) -> ComponentNode:
    scene = TrackedScene(clip.source, clip.ref, clip.pins, clip.sides)
    return _node(clip, scene, SceneInputs(), implementation, {})


def offline_gpu_settings(config: MultiviewSceneConfig) -> dict[str, dict[str, Any]]:
    """Build the same declarations from validated assets without binding to CUDA."""
    return {
        name: {
            "recipe": RECIPE,
            "models": model_identities(
                component.model_specs(require_environment=False), file_identity
            ),
        }
        for name, component in (
            (HMR2, PinnedHMR2(config.people)),
            (GVHMR, GVHMRModule(config.people)),
        )
    }


def _execution(
    prepared: PreparedClip,
    config: MultiviewSceneConfig,
    implementations: Mapping[str, str],
    phase: str,
    gpu: Mapping[str, dict[str, Any]] | None = None,
) -> ClipExecution:
    def gpu_settings(name: str) -> Mapping[str, Any] | None:
        return None if gpu is None else gpu[name]

    views = _view_node(prepared, config, implementations[VIEWS])
    nodes = [
        _input_node(prepared, config, implementations[INPUT_NODE]),
        views if phase == "prepare" else replace(views, source="load"),
    ]
    if phase != "prepare":
        nodes.extend(
            (
                _hmr2_node(prepared, config, implementations[HMR2], gpu_settings(HMR2)),
                _gvhmr_node(
                    prepared, config, implementations[GVHMR], gpu_settings(GVHMR)
                ),
            )
        )
    scene_node = None
    if phase in ("run", "place", "verify"):
        nodes.extend(
            (
                _placement_node(prepared, config, implementations[PLACEMENT]),
                _scene_node(prepared, implementations[ASSEMBLY]),
            )
        )
        scene_node = ASSEMBLY
    if phase == "verify":
        nodes = [replace(node, source="load") for node in nodes]
    return ClipExecution(
        prepared.source.clip_id, nodes, prepared.store, scene_node=scene_node
    )


def verify_current_body_keys(
    clip: FixedClip,
    store: StoreReader,
    components: Mapping[str, PinnedArtifact],
    config: MultiviewSceneConfig,
    implementations: Mapping[str, str],
    gpu: Mapping[str, dict[str, Any]],
) -> None:
    imported = components[INPUT_NODE]
    frozen = imported.load(FrozenInputs)
    prepared = PreparedClip(
        clip.source,
        ClipStore(store.root, store.source, memory_entries=0),
        ArtifactRef(**imported.reference),
        frozen.pins,
        frozen.people.sides,
        clip.index,
    )
    plan = ExecutionPlan([_execution(prepared, config, implementations, "verify", gpu)])
    for key in plan.order:
        node = key[1]
        try:
            decision = plan.decide(key)
        except (OSError, ValueError) as error:
            raise ValueError(
                f"{clip.key}: {node} must be regenerated: {error}"
            ) from error
        reference = decision.reference
        if reference is None or json_value(reference) != components[node].reference:
            raise ValueError(f"{clip.key}: {node} changed during release verification")
        plan.references[key] = reference


def verify_observed(clip: str, inputs: FrozenInputs, scene: SceneResult) -> None:
    if (
        not np.array_equal(scene.player_track_ids, inputs.people.grouped.identities)
        or not np.array_equal(
            scene.player_observed, inputs.people.grouped.visibility.any(axis=(1, 3))
        )
        or not np.array_equal(scene.player_kp_3d_vis, inputs.people.skeleton.valid)
        or any(
            getattr(scene, mask) is None
            for mask in ("player_valid", "player_heading_valid", "player_smpl_valid")
        )
    ):
        raise ValueError(
            f"{clip}: SceneResult does not preserve the raw selected tracks and observed mask"
        )


def _inventory(root: Path, artifact: PinnedArtifact, work: Path) -> dict[str, Any]:
    ref = artifact.reference
    return {
        **ref,
        "path": (root / ref["path"]).relative_to(work).as_posix(),
        "arrays": {
            (artifact.directory / name).relative_to(work).as_posix(): array["sha256"]
            for name, array in artifact.descriptor["arrays"].items()
        },
        "dependencies": artifact.descriptor["dependencies"],
        "implementation": artifact.descriptor["identity"].get("implementation"),
        "code_commit": artifact.descriptor["provenance"].get("code_commit"),
    }


def _recorded_body_cache(
    work: Path, keys: set[str], implementations: Mapping[str, str]
) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for phase in ("precompute", "run"):
        path = work_path(work, f"{phase}.json")
        if not path.exists():
            continue
        receipt = json.loads(path.read_bytes())
        expected = {
            "phase": phase,
            "status": "complete",
            "progress_sha256": PROGRESS_SHA256,
            "v5_manifest_sha256": V5_MANIFEST_SHA256,
            "tracking_config": json_value(TRACKING),
        }
        if (
            not isinstance(receipt, dict)
            or any(receipt.get(name) != value for name, value in expected.items())
            or not isinstance(receipt.get("queue_job"), str)
            or not receipt["queue_job"]
            or not isinstance(receipt.get("clips"), dict)
            or any(
                receipt.get("body_implementations", {}).get(node)
                != implementations[node]
                for node in PRECOMPUTE_NODES
            )
        ):
            raise ValueError(
                f"Incompatible GPU body cache receipt: {path.name}. Rerun prepare or precompute for the changed stages."
            )
        for key in keys.intersection(receipt["clips"]):
            records.setdefault(key, receipt["clips"][key])
        if keys == records.keys():
            return records
    missing = ", ".join(sorted(keys - records.keys()))
    raise ValueError(f"CPU placement requires recorded GPU body caches for: {missing}")


def run_phase(
    inputs: FixedInputs,
    rows: list[dict[str, Any]],
    work: Path,
    profile: str,
    phase: str,
    *,
    overrides: Mapping[str, object],
) -> dict[str, Any]:
    gpu = phase in ("run", "precompute")
    if gpu and not all(
        os.environ.get(name) for name in ("TENNIS_RUN_ID", "TENNIS_GPU_RESOURCE")
    ):
        raise ValueError(f"Run {phase} through the shared training queue")
    config = configure_body(inputs.progress["pipeline_config_yaml"], overrides)
    implementations = body_implementations(PROJECT_ROOT / "src")
    precomputed = (
        _recorded_body_cache(work, {row["clip_id"] for row in rows}, implementations)
        if phase == "place"
        else None
    )
    offline = offline_gpu_settings(config) if phase == "place" else None
    commit = source_commit()
    queue_id = os.environ.get("TENNIS_RUN_ID") if gpu else None
    receipt = work_path(work, f"{phase}.recording.json")
    tracking: dict[str, PinnedArtifact] = {}
    clips: dict[str, FixedClip] = {}
    executions: list[ClipExecution] = []
    timing: dict[str, dict[str, Any]] = {}
    devices = ("cuda:0",) if gpu else ()

    with InferenceRecorder(
        receipt,
        metadata={"phase": phase, "commit": commit, "queue_job": queue_id},
        devices=devices,
    ):
        for row in rows:
            key = row["clip_id"]
            with (
                recording_context(clip_id=key),
                span("artifact_load", operation="verify_fixed_inputs"),
            ):
                start = perf_counter()
                clip = inputs.read_clip(row, verify_upstream=phase == "prepare")
                timing[key] = {"fixed_inputs_seconds": perf_counter() - start}
            clips[key] = clip
            root = track_store(work, clip)
            body = body_store(work, clip)
            if phase == "prepare" and not _has_component(root, TRACK_NODE):
                start = perf_counter()
                with (
                    recording_context(clip_id=key),
                    span("preprocess", operation="multiview_tracking"),
                ):
                    _build_tracking(clip, root)
                timing[key]["tracking_seconds"] = perf_counter() - start
            recorded = None if precomputed is None else precomputed[key]
            expected_track = (
                None
                if recorded is None
                else _recorded_reference(work, root, recorded["track"])
            )
            track = verified_track(clip, root, inputs.checks, expected=expected_track)
            tracking[key] = track
            cached: dict[str, PinnedArtifact] = {}
            if phase == "prepare":
                start = perf_counter()
                with (
                    recording_context(clip_id=key),
                    span("preprocess", operation="bind_player_observations"),
                ):
                    frozen = _bind_players(clip, track, config)
                    prepared = prepare_store(
                        body,
                        clip.source,
                        frozen,
                        clip.index,
                        adapter_settings(config, implementations[INPUT_NODE]),
                        code_commit=commit,
                    )
                timing[key]["bind_players_seconds"] = perf_counter() - start
            else:
                prepared, cached = _load_prepared(
                    clip,
                    body,
                    track,
                    implementations,
                    inputs.checks,
                    required=PRECOMPUTE_NODES
                    if recorded is not None
                    else (INPUT_NODE, VIEWS),
                    expected=None
                    if recorded is None
                    else {
                        node: _recorded_reference(
                            work, body, recorded["components"][node]
                        )
                        for node in PRECOMPUTE_NODES
                    },
                )
            if recorded is None:
                execution = _execution(prepared, config, implementations, phase)
            else:
                for node in PRECOMPUTE_NODES:
                    if (
                        _inventory(body, cached[node], work)
                        != recorded["components"][node]
                    ):
                        raise ValueError(
                            f"{key}: {node} differs from the recorded GPU body cache"
                        )
                execution = _execution(
                    prepared, config, implementations, phase, offline
                )
            executions.append(execution)
            print(f"{key} {phase} bound T2 {track.reference['sha256']}", flush=True)

        plan = ExecutionPlan(executions)
        executor = PlanExecutor(plan, code_commit=commit)

        def finalize(key: str) -> None:
            clip = clips[key]
            scene, _ = executor.finalize_clip(key)
            frozen = executor.output((key, INPUT_NODE))
            verify_observed(clip.key, frozen, scene)

        executor.run(on_clip_complete=finalize if phase in ("run", "place") else None)

    measurements = json.loads(receipt.read_bytes())
    if measurements["status"] != "complete":
        raise ValueError(
            f"Inference recording failed: {measurements['measurement_errors']}"
        )
    wanted = (
        (INPUT_NODE, VIEWS)
        if phase == "prepare"
        else PRECOMPUTE_NODES
        if phase == "precompute"
        else SCENE_NODES
    )
    inventory = {}
    for key, clip in clips.items():
        root = body_store(work, clip)
        store = StoreReader(root / "scene.json")
        track = tracking[key]
        artifacts = verify_body_lineage(
            store,
            _input_pins(clip, track),
            implementations,
            wanted,
            checks=inputs.checks,
        )
        inventory[key] = {
            "frames": clip.source.num_frames,
            "source_sha256": clip.pins["source_sha256"],
            "source_range": clip.source_range(),
            "appearance": clip.appearance,
            "track": _inventory(track_store(work, clip), track, work),
            "components": {
                node: _inventory(root, artifact, work)
                for node, artifact in artifacts.items()
            },
            "scene_index": {
                "path": store.index_path.relative_to(work).as_posix(),
                "sha256": sha256_file(store.index_path),
            },
        }
        if phase in ("run", "place"):
            export = indexed_scene_path(store.index_path)
            inventory[key]["scene"] = {
                "path": export.relative_to(work).as_posix(),
                "sha256": sha256_file(export),
            }
        timing[key]["nodes"] = {
            name: {"seconds": seconds, "status": plan.statuses[(key, name)]}
            for (clip_id, name), seconds in plan.seconds.items()
            if clip_id == key
        }
    document = {
        "status": "complete",
        "phase": phase,
        "commit": commit,
        "body_implementations": {node: implementations[node] for node in wanted},
        "tracking_config": json_value(TRACKING),
        "placement_profile": profile,
        "placement": json_value(config.player_placement),
        "progress_sha256": PROGRESS_SHA256,
        "v5_manifest_sha256": V5_MANIFEST_SHA256,
        "queue_job": queue_id,
        "recording": {
            "path": receipt.relative_to(work).as_posix(),
            "sha256": sha256_file(receipt),
        },
        "total_wall_seconds": measurements["total_wall_seconds"],
        "resources": measurements["resources"],
        "timing": timing,
        "clips": inventory,
    }
    write_json_atomic(work_path(work, f"{phase}.json"), document)
    if phase in ("run", "place"):
        write_json_atomic(work_path(work, ASSEMBLY_RECEIPT), document)
    return document
