"""Replay the adopted four-camera GVHMR placement inputs without inference."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from src.submodules.configuration import (
    BackendConfig,
    BatchedRuntimeConfig,
    BodyRuntimeConfig,
    SmplAssetPaths,
)
from src.tennis_scene.motion_alignment.temporal import TemporalPlacementConfig
from src.tennis_scene.multiview_scene.inputs import (
    INPUT_NODE,
    RECIPE,
    FrozenInputs,
    PlayerInputs,
    read_payload,
)
from src.tennis_scene.multiview_scene.recipe import body_placement_bindings
from src.tennis_scene.pipeline.components.body.body_placement import (
    BodyPlacementOutput,
    SmplGeometry,
)
from src.tennis_scene.pipeline.components.body.body_view_selection import (
    BodyViewSelectionOutput,
)
from src.tennis_scene.pipeline.components.body.gvhmr import GVHMROutput
from src.tennis_scene.pipeline.components.body.hmr2_features import (
    validate_body_selection,
)
from src.tennis_scene.pipeline.components.body.reconstruction import (
    BodyGeometryModel,
    PlacementTrace,
    ReconstructedPlayers,
    reconstruct_player_bodies,
)
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.runtime.model_assets import (
    BodyModelConfig,
    file_identity,
)
from src.tennis_scene.pipeline.storage.codec import restore_type
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.geometry.triangulation import PinholeCamera

# The v5 archive schema remains fixed as the live solver configuration evolves.
_V5_PLACEMENT_FIELDS = frozenset(
    {
        "data_sigma_m",
        "root_acceleration_sigma",
        "yaw_acceleration_sigma",
        "temporal_weight",
        "min_joints",
        "min_scale_pairs",
        "min_scale",
        "max_scale",
        "max_reprojection_rms_px",
        "reprojection_weight_sigma_px",
        "max_nfev",
    }
)


@dataclass(frozen=True)
class PlacementClip:
    store: StoreReader
    source: ClipSource
    people: PlayerInputs
    cameras: tuple[PinholeCamera, ...]
    selection: BodyViewSelectionOutput
    recovered: GVHMROutput
    settings: dict[str, Any]

    def config(
        self, overrides: Mapping[str, object] | None = None
    ) -> TemporalPlacementConfig:
        """Resolve the archived v5 configuration and explicit comparison overrides."""
        saved = self.settings.get("placement")
        if not isinstance(saved, Mapping):
            raise ValueError("Saved body placement has no configuration mapping")
        missing_saved = _V5_PLACEMENT_FIELDS - saved.keys()
        if missing_saved:
            missing = ", ".join(sorted(missing_saved))
            raise ValueError(f"Saved v5 placement configuration is missing: {missing}")

        fields_in_use = {
            field.name for field in fields(TemporalPlacementConfig) if field.init
        }
        changes = dict(overrides) if overrides is not None else {}
        for origin, values in (
            ("saved placement configuration", saved),
            ("replay overrides", changes),
        ):
            unknown = values.keys() - fields_in_use
            if unknown:
                unexpected = ", ".join(sorted(unknown))
                raise ValueError(f"Unknown fields in {origin}: {unexpected}")
        settings: dict[str, Any] = {**saved, **changes}
        missing_runtime = fields_in_use - settings.keys()
        if missing_runtime:
            missing = ", ".join(sorted(missing_runtime))
            raise ValueError(f"Replay requires explicit overrides for: {missing}")
        return TemporalPlacementConfig(**settings)

    def resolved_config(
        self, config: TemporalPlacementConfig
    ) -> TemporalPlacementConfig:
        scale = self.source.pixel_threshold_scale
        return replace(
            config,
            max_reprojection_rms_px=config.max_reprojection_rms_px * scale,
            reprojection_weight_sigma_px=config.reprojection_weight_sigma_px * scale,
        )

    @property
    def mesh_gate_px(self) -> float:
        return float(self.settings["reprojection_px"]) * float(
            self.source.pixel_threshold_scale
        )

    def read_saved_placement(self) -> ReconstructedPlayers:
        players: ReconstructedPlayers | None = read_payload(
            self.store, "body_placement", "placed_bodies", 1, BodyPlacementOutput
        ).players
        if players is None or players.root_valid.shape != (
            len(self.people.grouped.identities),
            self.source.num_frames,
        ):
            raise ValueError(
                f"Saved placement has an unexpected player/frame axis: {self.source.clip_id}"
            )
        return players

    def verify_geometry_assets(
        self, asset_paths: Mapping[str, Path]
    ) -> dict[str, dict[str, Any]]:
        expected = self.settings["models"]["body"]["assets"]
        if asset_paths.keys() != expected.keys():
            raise ValueError(
                f"Body model assets differ from saved placement: {self.source.clip_id}"
            )
        verified = {name: file_identity(path) for name, path in asset_paths.items()}
        for name, record in verified.items():
            if record["sha256"] != expected[name]["sha256"]:
                raise ValueError(
                    f"Body model asset checksum mismatch: {name} ({record['path']})"
                )
        return verified


def _placement_descriptor(store: StoreReader) -> dict[str, Any]:
    recipe = body_placement_bindings()
    absent = recipe.keys() - store.references.keys()
    if absent:
        raise ValueError(
            f"Saved placement is missing required components: {', '.join(sorted(absent))}"
        )
    descriptors: dict[str, dict[str, Any]] = {
        node: store.descriptor(node) for node in recipe
    }
    for node, bindings in recipe.items():
        expected = {
            port: store.references[producer] for port, producer in bindings.items()
        }
        if descriptors[node].get("dependencies") != expected:
            ports = ", ".join(expected) or "none"
            raise ValueError(
                f"Saved {node} dependencies disagree with the multiview recipe "
                f"(required ports: {ports})"
            )
    return descriptors["body_placement"]


def open_placement_clip(index: Path, *, scene_sha256: str) -> PlacementClip:
    """Load a pinned index and its typed geometry and body records read-only."""
    index_bytes = index.read_bytes()
    if hashlib.sha256(index_bytes).hexdigest() != scene_sha256:
        raise ValueError(f"Scene index checksum mismatch: {index}")
    store = StoreReader(index, document=json.loads(index_bytes))
    source: ClipSource = restore_type(store.source, ClipSource)
    if len(source.camera_ids) != 4 or document_digest(source) != store.source_sha256:
        raise ValueError(f"Expected the recorded four-camera ClipSource: {index}")
    placement = _placement_descriptor(store)

    frozen = read_payload(store, INPUT_NODE, INPUT_NODE, 1, FrozenInputs)
    selection = read_payload(
        store, "body_view_selection", "body_view_selection", 1, BodyViewSelectionOutput
    )
    recovered = read_payload(store, "gvhmr", "body_parameters", 2, GVHMROutput)
    validate_body_selection(source, selection)
    people, geometry = frozen.people, frozen.alignment.geometry
    settings = placement["identity"]["settings"]
    if (
        settings["recipe"] != RECIPE
        or settings["models"]["body"]["architecture"] != "smplx_supermotion_smpl_coco17"
        or geometry is None
        or tuple(c.camera_id for c in geometry.cameras) != source.camera_ids
        or (people.raw.camera_ids, people.raw.fps, people.raw.size)
        != (source.camera_ids, source.fps, source.size)
    ):
        raise ValueError(
            f"Placement recipe, source cameras or timeline disagree: {index}"
        )
    ids = tuple(int(identity) for identity in people.grouped.identities)
    if (
        len(ids) != 4
        or len(set(ids)) != 4
        or tuple(s.person_id for s in selection.selections) != ids
        or tuple(b.person_id for b in recovered.bodies) != ids
        or people.source_rows.shape != (4, 4, source.num_frames)
        or people.skeleton.valid.shape != (4, source.num_frames, 17)
    ):
        raise ValueError(f"Selected IDs or player-frame axes disagree: {index}")
    for selected, body in zip(selection.selections, recovered.bodies, strict=True):
        if body.camera_id != selected.camera_id or len(body.segments) != len(
            selected.requests
        ):
            raise ValueError(
                f"GVHMR did not use the saved camera/segments for ID {body.person_id}"
            )
        for request, observed, segment in zip(
            selected.requests, selected.observed_samples, body.segments, strict=True
        ):
            if (
                not np.array_equal(request.source_frames, segment.source_frames)
                or observed != segment.observed_samples
                or segment.parameters.body_pose.shape
                != (len(segment.source_frames), 63)
            ):
                raise ValueError(
                    f"GVHMR rows do not match the selected source frames for ID {body.person_id}"
                )
    return PlacementClip(
        store, source, people, geometry.cameras, selection, recovered, settings
    )


def geometry_asset_paths(body_models_dir: Path) -> dict[str, Path]:
    """Resolve the standard public SMPL assets under an explicitly supplied directory."""
    root = body_models_dir.resolve(strict=True)
    return {
        "body_model": root / "smplx" / "SMPLX_NEUTRAL.npz",
        "smpl_hmr2_mean_params": root / "gvhmr" / "smpl_mean_params.npz",
        "smpl_smplx_to_smpl": root / "gvhmr" / "smplx2smpl_sparse.pt",
        "smpl_smpl_coco17_regressor": root / "gvhmr" / "smpl_coco17_J_regressor.pt",
        "smpl_smplx_verts437": root / "gvhmr" / "smplx_verts437.pt",
        "smpl_smpl_neutral_joint_regressor": root
        / "gvhmr"
        / "smpl_neutral_J_regressor.pt",
    }


def cpu_body_models(
    clip: PlacementClip, asset_paths: Mapping[str, Path]
) -> BodyModelConfig:
    """Resolve pinned SMPL geometry on the CPU without loading inference models."""
    clip.verify_geometry_assets(asset_paths)
    smpl = SmplAssetPaths(
        **{
            field.name: asset_paths[f"smpl_{field.name}"].resolve(strict=True)
            for field in fields(SmplAssetPaths)
        }
    )
    runtime = BatchedRuntimeConfig(1, BackendConfig("fp32", ()))
    hmr2 = clip.store.descriptor("hmr2_features")["identity"]["settings"]["models"][
        "features"
    ]["assets"]
    gvhmr = clip.store.descriptor("gvhmr")["identity"]["settings"]["models"]["mesh"][
        "assets"
    ]
    directory = asset_paths["body_model"].absolute().parent.parent
    if (directory / "smplx" / "SMPLX_NEUTRAL.npz") != asset_paths[
        "body_model"
    ].absolute():
        raise ValueError("Geometry must use the standard neutral SMPL-X asset path")
    return BodyModelConfig(
        hmr2_checkpoint=Path(hmr2["checkpoint"]["path"]),
        gvhmr_checkpoint=Path(gvhmr["gvhmr"]["path"]),
        body_models_dir=directory,
        smpl_assets=smpl,
        runtime=BodyRuntimeConfig("cpu", runtime, True, runtime),
    )


@contextmanager
def cpu_geometry(
    clip: PlacementClip, asset_paths: Mapping[str, Path]
) -> Iterator[SmplGeometry]:
    """Load deterministic SMPL geometry reconstructed from cached parameters."""
    body = SmplGeometry(cpu_body_models(clip, asset_paths))
    try:
        body.load()
        yield body
    finally:
        body.unload()


def replay_placement(
    clip: PlacementClip,
    body: BodyGeometryModel,
    *,
    config: TemporalPlacementConfig,
    trace_sink: Callable[[int, PlacementTrace], None] | None = None,
) -> ReconstructedPlayers:
    """Run the production placement core with the specified solver config."""
    return reconstruct_player_bodies(
        clip.people.grouped,
        clip.people.raw,
        clip.people.skeleton,
        clip.cameras,
        clip.recovered,
        body=body,
        reprojection_px=clip.mesh_gate_px,
        placement_config=clip.resolved_config(config),
        trace_sink=trace_sink,
    )


def placement_parity(
    saved: ReconstructedPlayers, replay: ReconstructedPlayers
) -> dict[str, Any]:
    """Compare exact masks/codes and metric positions on common valid rows."""
    if saved.root_valid.shape != replay.root_valid.shape:
        raise ValueError("Saved and replayed placement axes differ")
    common = saved.root_valid & replay.root_valid
    distance = np.linalg.norm(
        saved.position[common].astype(np.float64) - replay.position[common], axis=-1
    )
    return {
        "root_valid_differences": int(
            np.count_nonzero(saved.root_valid != replay.root_valid)
        ),
        "heading_valid_differences": int(
            np.count_nonzero(saved.heading_valid != replay.heading_valid)
        ),
        "mesh_valid_differences": int(
            np.count_nonzero(saved.smpl_valid != replay.smpl_valid)
        ),
        "root_reason_differences": int(
            np.count_nonzero(saved.root_reasons != replay.root_reasons)
        ),
        "common_valid_positions": int(distance.size),
        "position_exact_rows": int(np.count_nonzero(distance == 0)),
        "position_max_m": float(distance.max()) if distance.size else None,
        "position_p95_m": float(np.quantile(distance, 0.95)) if distance.size else None,
    }
