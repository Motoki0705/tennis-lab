"""Carry the media, annotations and observations of a published match into a new build.

The published match is only read. Every file is copied: a match directory is one
storage unit and must not share hardlinks with another one.
"""

from __future__ import annotations

import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.tennis_scene.ball_events.annotation import read_event_annotation
from src.tennis_scene.ball_positions import load_ball_positions
from src.tennis_scene.evaluation.identity_transfer import transfer_player_rows
from src.tennis_scene.evaluation.match import (
    ClipIdentityReference,
    read_player_identity_reference,
    read_visual_hitter_reference,
)
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.human_annotation.export import (
    ClipExportPlan,
    ExportSettings,
    verify_existing_export,
)
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import MatchInventory, read_match_inventory
from src.tennis_scene.multiview_tracking.storage import NODE as TRACKS_NODE
from src.tennis_scene.multiview_tracking.storage import read_tracks
from src.tennis_scene.pipeline.imports.external_ball_update import POSITIONS_NODE
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ExecutionPlan,
)
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.io import json_value, write_json_atomic

from . import geometry, publication
from .inputs import copy_verified
from .progress import StageFailure, StageResult

if TYPE_CHECKING:
    from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
    from src.tennis_scene.pipeline.orchestration.clip_inputs import PreparedDatasetClip
    from src.tennis_scene.pipeline.video_court.store import VideoCourtArtifact

INDEPENDENT_EVENTS = "independent_ball_events"
# Compiled engines repeat the weights in a form that belongs to one GPU and driver.
_ENGINE_PREFIX = "engine_"


def identity_differences(
    saved: Any, current: Any, field: str = ""
) -> dict[str, dict[str, Any]]:
    """Compare two identities by field. A file counts as equal when its hash is."""
    if isinstance(saved, Mapping) and isinstance(current, Mapping):
        if saved.keys() == current.keys() == {"path", "sha256"}:
            saved, current = ({"sha256": side["sha256"]} for side in (saved, current))
        rows = {}
        for key in sorted(saved.keys() | current.keys()):
            name = f"{field}.{key}" if field else str(key)
            if key in saved and key in current:
                rows.update(identity_differences(saved[key], current[key], name))
            else:
                side, value = (
                    ("saved", saved[key]) if key in saved else ("current", current[key])
                )
                rows[name] = {side: value}
        return rows
    return {} if saved == current else {field: {"saved": saved, "current": current}}


def model_weights(identity: Mapping[str, Any]) -> dict[str, Any]:
    """The architecture and files that decide a model's values, without its engines."""
    return {
        role: {
            "architecture": model["architecture"],
            "files": {
                name: asset["sha256"]
                for name, asset in model["assets"].items()
                if not name.startswith(_ENGINE_PREFIX)
            },
        }
        for role, model in identity["settings"].get("models", {}).items()
    }


def observation_plan(
    output: MatchLayout,
    clips: Sequence[PreparedDatasetClip],
    runtime: PipelineRuntimeConfig,
    court: VideoCourtArtifact,
    code: str,
) -> ExecutionPlan:
    """Declare what the ``observations`` stage of this checkout would compute."""
    runs = []
    for clip in clips:
        source = clip.media.source
        nodes = geometry.standard_definition(
            runtime,
            source,
            code_identity=code,
            video_court=court,
            observations_only=True,
        )
        store = ClipStore(
            output.clip_scene_dir(clip.inputs.record.clip_name),
            json_value(source),
            memory_entries=0,
        )
        targets = (
            "court_calibration",
            *(
                f"{name}/{camera}"
                for camera in source.camera_ids
                for name in ("person_pose_features", "person_appearance_features")
            ),
        )
        runs.append(ClipExecution(source.clip_id, nodes, store, targets=targets))
    return ExecutionPlan(runs)


@dataclass(frozen=True)
class CarriedMatch:
    inventory: MatchInventory

    @classmethod
    def open(
        cls,
        source: MatchLayout,
        fingerprints: Mapping[str, str],
        names: Sequence[str],
    ) -> CarriedMatch:
        """Require a published match whose videos and human inputs are unchanged."""
        if not source.manifest_json.is_file():
            raise ValueError("--rebuild requires a published match with manifest.json")
        inventory = read_match_inventory(source.root)
        if set(names) != set(source.clip_names()):
            raise ValueError(
                "The shared court belongs to all published clips. "
                "--rebuild cannot select or add clips"
            )
        changed = [
            name
            for name, digest in fingerprints.items()
            if inventory.checksums.get(name) != digest
        ]
        if changed:
            raise ValueError(
                "Match inputs changed since publication: " + ", ".join(changed)
            )
        return cls(inventory)

    @property
    def source(self) -> MatchLayout:
        return self.inventory.layout

    def identity(self) -> dict[str, str]:
        return {
            "manifest_sha256": self.inventory.manifest_sha256,
            "reconstruction_checksums_sha256": self.inventory.reconstruction_checksums_sha256,
        }

    def _copy(self, output: MatchLayout, *paths: Path) -> dict[Path, str]:
        """Copy published files and return the new paths with their checksums."""
        copies = {}
        for path in paths:
            reference = self.inventory.reference(path)
            destination = output.root / reference["path"]
            copy_verified(path, destination, reference["sha256"], output)
            copies[destination] = reference["sha256"]
        return copies

    def labels(self, output: MatchLayout) -> StageResult:
        """Carry the labels that name clips, frames and events, not tracked players."""
        source = self.source
        events = (
            source.evaluation_dir / INDEPENDENT_EVENTS / f"{name}.json"
            for name in source.clip_names()
        )
        files = self._copy(
            output,
            source.evaluation_splits_json,
            *(path for path in events if path.exists()),
        )
        # Later reviews edit this file, so it stays outside the stage receipt.
        review = output.point_outcome_review_json
        if source.point_outcome_review_json.exists() and not review.exists():
            self._copy(output, source.point_outcome_review_json)
        # These name tracks, so ``identities`` rewrites them once the new tracks exist.
        for path in (
            source.evaluation_player_identity_json,
            source.evaluation_visual_hitters_json,
        ):
            if path.exists():
                self.inventory.verify_file(path)
        return StageResult(tuple(files), digests=files)

    def media(
        self, output: MatchLayout, plan: ClipExportPlan, settings: ExportSettings
    ) -> StageResult:
        """Copy clips that the current edits, synchronization and size would export."""
        if not verify_existing_export(plan, settings):
            raise ValueError(f"{plan.clip_name}: the published match has no clip media")
        files = self._copy(
            output,
            self.source.clip_json(plan.clip_name),
            *(
                self.source.clip_video(plan.clip_name, camera.camera_id)
                for camera in plan.cameras
            ),
        )
        return StageResult(tuple(files), digests=files)

    def annotation(self, output: MatchLayout, clip: PreparedDatasetClip) -> StageResult:
        name, inputs = clip.inputs.record.clip_name, clip.inputs
        media = inputs.media_sha256
        positions, details = self._positions(output, name, media)
        (events,) = self._copy(output, self.source.ball_events_json(name))
        manifest = ClipManifest.load(inputs.clip_dir)
        load_ball_positions(positions, manifest, media_sha256=media)
        saved = read_event_annotation(events)
        if (saved.clip_id, saved.num_frames, dict(saved.media_sha256)) != (
            inputs.record.clip_id,
            clip.media.source.num_frames,
            dict(media),
        ):
            raise ValueError(f"{name}: saved events name other clip media")
        return StageResult((positions, events), details)

    def _positions(
        self, output: MatchLayout, name: str, media: Mapping[str, str]
    ) -> tuple[Path, dict[str, Any]]:
        """Carry the ball positions, stating the metadata that older files leave out."""
        path = self.source.ball_positions_json(name)
        document = self.inventory.read_json(path)
        metadata = document.get("metadata") or {}
        added: dict[str, Any] = {}
        if "media_sha256" not in metadata:
            self._require_annotated_media(name, media)
            added["media_sha256"] = dict(media)
        if "annotation" not in metadata:
            added["annotation"] = {"model": document["created_by"], "effort": None}
        if not added:
            (copy,) = self._copy(output, path)
            return copy, {}
        destination = output.ball_positions_json(name)
        write_json_atomic(destination, {**document, "metadata": {**metadata, **added}})
        return destination, {
            "added_metadata": added,
            "source_sha256": self.inventory.reference(path)["sha256"],
        }

    def _require_annotated_media(self, name: str, media: Mapping[str, str]) -> None:
        """The published scene pins the positions file and the videos it belongs to."""
        index = self.source.clip_scene_dir(name) / "scene.json"
        self.inventory.verify_file(index)
        scene = StoreReader(index)
        positions = self.inventory.reference(self.source.ball_positions_json(name))
        videos = {row["camera_id"]: row["sha256"] for row in scene.source["videos"]}
        if scene.descriptor(POSITIONS_NODE)["payload"]["sha256"] != positions[
            "sha256"
        ] or videos != dict(media):
            raise ValueError(
                f"{name}: neither the ball positions nor the published scene show "
                "which media the positions belong to"
            )

    def court(self, output: MatchLayout) -> StageResult:
        pointer = self.source.shared_scene_dir / "court.json"
        pins = self.inventory.read_json(pointer)
        files = self._copy(
            output, pointer, *sorted(publication._court_files(self.source))
        )
        return StageResult(
            tuple(files), {key: pins[key] for key in ("court", "drift")}, files
        )

    def observations(
        self,
        output: MatchLayout,
        clips: Sequence[PreparedDatasetClip],
        runtime: PipelineRuntimeConfig,
        court: VideoCourtArtifact,
        code: str,
        *,
        accepted: str | None,
        report: Path,
    ) -> StageResult:
        """Adopt saved observations after comparing them with this checkout's plan.

        Other weights, schemas or inputs are an error. Any other difference needs
        the digest of exactly that list of differences.
        """
        names = {
            clip.media.source.clip_id: clip.inputs.record.clip_name for clip in clips
        }
        for clip in clips:
            court.check_source(clip.media.source)
        plan = observation_plan(output, clips, runtime, court, code)
        readers = {}
        for clip_id, name in names.items():
            index = self.source.clip_scene_dir(name) / "scene.json"
            self.inventory.verify_file(index)
            readers[clip_id] = StoreReader(index)
        keys = [key for key in plan.order if key in plan.required]
        found: dict[str, dict[str, list[Any]]] = {}
        identities = {}
        for key in keys:
            clip_id, node = key
            component = node.split("/")[0]
            reader = readers[clip_id]
            if node not in reader.references:
                raise ValueError(f"{clip_id}: the published match has no {node}")
            saved = reader.descriptor(node)["identity"]
            current = plan.decide(key).identity
            for field in ("schema", "version", "scope", "dependencies"):
                if saved[field] != current[field]:
                    raise ValueError(f"{clip_id}: saved {node} has another {field}")
            used, selected = model_weights(saved), model_weights(current)
            if used != selected:
                names_used, names_selected = (
                    sorted(model["architecture"] for model in models.values())
                    for models in (used, selected)
                )
                changed = sorted(identity_differences(used, selected))
                raise ValueError(
                    f"{clip_id}: saved {node} used other weights: {names_used}, "
                    f"selected {names_selected}, {len(changed)} differences such as "
                    f"{changed[0]}. Select the saved models with --person-detector "
                    "and --person-pose"
                )
            fields = found.setdefault(component, {})
            for field, row in identity_differences(saved, current).items():
                rows = fields.setdefault(field, [])
                if row not in rows:
                    rows.append(row)
            identities[key] = saved
            plan.references[key] = ArtifactRef(**reader.references[node])
        differences = {name: fields for name, fields in found.items() if fields}
        digest = document_digest(differences) if differences else None
        details = {"differences": differences, "accepted": digest}
        if digest is not None and accepted != digest:
            write_json_atomic(report, {"digest": digest, "differences": differences})
            summary = ", ".join(
                f"{name}: {len(fields)}" for name, fields in differences.items()
            )
            raise StageFailure(
                "Saved observations were computed with other code or settings "
                f"(differing fields: {summary}). Read {report.name} in the build workspace. "
                f"To use them unchanged, pass --accept-observations {digest}",
                {"differences": differences, "digest": digest},
            )
        files: list[Path] = []
        for key in keys:
            clip_id, node = key
            files.extend(self._adopt(plan, key, readers[clip_id], identities[key]))
        for reader in readers.values():
            reader.assert_unchanged()
        return StageResult(tuple(files), details)

    def _adopt(
        self,
        plan: ExecutionPlan,
        key: tuple[str, str],
        reader: StoreReader,
        identity: Mapping[str, Any],
    ) -> tuple[Path, ...]:
        clip_id, node = key
        store, reference = plan.clips[clip_id].store, plan.references[key]
        original = (reader.root / reference.path).parent
        arrays = reader.descriptor(node)["arrays"]
        with store.stage_artifact(node) as directory:
            for name in (Path(reference.path).name, *arrays):
                shutil.copyfile(original / name, Path(directory) / name)
            # The store checks the descriptor, every array and the dependencies.
            store.adopt_artifact(
                Path(directory),
                node,
                reference,
                schema=plan.nodes[key].io.output_schema,
                version=plan.nodes[key].io.version,
                identity=identity,
                dependencies=plan.decide(key).dependencies,
            )
        files: tuple[Path, ...] = geometry.artifact_files(store.root, reference)
        return files

    def require_orientation(
        self, clip_ids: Sequence[str], side: Mapping[str, Any]
    ) -> None:
        """The carried events name court ends, so the ends must not have moved."""
        saved = self.inventory.read_json(
            self.source.shared_scene_dir / "court_side.json"
        )
        for clip_id in clip_ids:
            decision = saved["clips"][clip_id]["decision"]
            for field in ("reference_camera", "view_half_turns"):
                if decision[field] != side[field]:
                    raise ValueError(
                        f"{clip_id}: the court orientation changed ({field}: "
                        f"{decision[field]} to {side[field]}), so the saved events "
                        "name the wrong court ends"
                    )

    def identities(self, output: MatchLayout) -> StageResult:
        """Name the rebuilt tracks by the reviewed players of the shared detections."""
        source = self.source
        identity = source.evaluation_player_identity_json
        hitters = source.evaluation_visual_hitters_json
        if not identity.exists():
            # Hitters are named by the players that the identity file registers.
            left = [source.relative(hitters)] if hitters.exists() else []
            return StageResult((), {"not_carried": left})
        digest = self.inventory.verify_file(identity)
        reviewed = read_player_identity_reference(source)
        clips, shares = {}, {}
        for name, saved in reviewed.clips.items():
            clips[name], shares[name] = self._rebuilt_identity(
                output, name, saved, reviewed.registry_ids
            )
        rebuilt = reviewed.model_copy(
            update={"method": f"detection_rows_of:{reviewed.method}", "clips": clips}
        )
        path = output.evaluation_player_identity_json
        write_json_atomic(path, rebuilt.model_dump(mode="json"))
        files, checked = [path], read_player_identity_reference(output)
        if hitters.exists():
            files.extend(self._copy(output, hitters))
            read_visual_hitter_reference(output, checked)
        return StageResult(
            tuple(files),
            {
                "not_carried": [],
                "source_sha256": digest,
                "statuses": dict(
                    Counter(
                        row["status"] for clip in clips.values() for row in clip.per_player
                    )
                ),
                "named_shares": shares,
            },
        )

    def _rebuilt_identity(
        self,
        output: MatchLayout,
        name: str,
        saved: ClipIdentityReference,
        registry: Sequence[str],
    ) -> tuple[ClipIdentityReference, list[float]]:
        roots = [match.clip_scene_dir(name) for match in (self.source, output)]
        self.inventory.verify_file(roots[0] / "scene.json")
        previous, rebuilt = (StoreReader(root / "scene.json") for root in roots)
        tracking = previous.references[TRACKS_NODE]
        if not saved.names_tracks_of(
            tracking, previous.descriptor(TRACKS_NODE)["provenance"]
        ):
            raise ValueError(f"{name}: the reviewed identities name other tracks")
        detections = [
            {
                node: reference["artifact_id"]
                for node, reference in reader.references.items()
                if node.startswith("person_detection/")
            }
            for reader in (previous, rebuilt)
        ]
        if not detections[0] or detections[0] != detections[1]:
            raise ValueError(f"{name}: the tracks do not group the same detections")
        current = rebuilt.references[TRACKS_NODE]
        rows, shares = transfer_player_rows(
            read_tracks(roots[0], expected_artifact_id=tracking["artifact_id"]),
            saved.per_player,
            read_tracks(roots[1], expected_artifact_id=current["artifact_id"]),
            registry,
        )
        return ClipIdentityReference(
            num_frames=saved.num_frames,
            tracking_artifact_id=current["artifact_id"],
            tracking_sha256=current["sha256"],
            per_player=rows,
        ), shares

    def record(
        self, output: MatchLayout, stages: Mapping[str, Mapping[str, Any]]
    ) -> StageResult:
        """Publish what came from the previous match, file by file."""
        path = output.shared_scene_dir / "carry_over.json"
        prefix = f"working/{output.match_id}/"
        carried = {
            name: row for name, row in stages.items() if name.startswith("carry_over/")
        }
        write_json_atomic(
            path,
            {
                "schema": "tennis_scene.match_carry_over",
                "schema_version": 1,
                "source": self.identity(),
                "files": {
                    file.split(prefix, 1)[1]: digest
                    for row in carried.values()
                    for file, digest in row["files"].items()
                },
                "observations": carried["carry_over/observations"]["details"],
                "amended": {
                    f"ai_annotation/ball_positions/{name.rsplit('/', 1)[1]}.json": row[
                        "details"
                    ]
                    for name, row in carried.items()
                    if name.startswith("carry_over/annotation/") and row["details"]
                },
                "identities": carried["carry_over/identities"]["details"],
            },
        )
        return StageResult((path,))
