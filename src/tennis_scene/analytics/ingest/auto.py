"""Read release observations and inputs permitted in an automatic statistics run."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from src.tennis_scene.analytics.events import (
    EventStream,
    StreamEvent,
    coverage_intervals,
    stream_coverage,
)
from src.tennis_scene.analytics.geometry import GeometryEvent, MatchFormat
from src.tennis_scene.analytics.ingest.input_files import json_object, sha256_value
from src.tennis_scene.analytics.ingest.published_clip import PublishedClipManifest
from src.tennis_scene.analytics.ingest.v4_reader import (
    _BenchmarkFiles,
    _clip_timeline,
    _splits,
)
from src.tennis_scene.analytics.point_outcome.auto_point import refined_rule_stream
from src.tennis_scene.analytics.point_outcome.inputs import (
    ObservationClip,
    read_unlabeled_observations,
)
from src.tennis_scene.analytics.profiles import resolve_profile
from src.tennis_scene.generate_dataset.manifest import (
    AUTO_WINDOW_RELEASE_SCHEMA,
    split_clip_id,
)
from src.tennis_scene.human_annotation.project import (
    MatchSettings,
    count_from_dict,
    count_to_dict,
)
from src.tennis_scene.player_identity.sidecars import (
    IDENTITY_FEATURES_NODE,
    PlayerIdentitySidecars,
    identity_feature_reference,
    load_player_identity_sidecars,
    pipeline_identity_inputs_digest,
)
from src.tennis_scene.schema import SceneResult
from src.utils.tennis_scoring import validate_before

_SCENE_COLUMNS = ("court_kp", "court_vis", "player_yaw")


@dataclass(frozen=True)
class AutoSettings:
    match: MatchSettings
    match_format: MatchFormat
    team_a_court_side: int | None
    initial_score: dict[str, list[int]]
    sha256: str


def read_settings(path: Path) -> AutoSettings:
    raw = path.read_bytes()
    settings = json_object(raw, "automatic match settings")
    required = {"rules", "match_format", "first_server", "initial_score"}
    if required - settings.keys() or settings.keys() - (
        required | {"team_a_court_side"}
    ):
        raise ValueError(
            "Match settings accept only rules, format, initial score, first server and court side"
        )
    match = MatchSettings.from_dict(
        {
            "sides": {"A": "A", "B": "B"},
            "rules": settings["rules"],
            "first_server": settings["first_server"],
        }
    )
    initial = count_from_dict(settings["initial_score"])
    validate_before(match.rules, initial)
    side = settings.get("team_a_court_side")
    if side is not None and (type(side) is not int or side not in (-1, 1)):
        raise ValueError("team_a_court_side must be -1, +1 or null")
    match_format = settings["match_format"]
    if match_format not in ("singles", "doubles"):
        raise ValueError("match_format must be singles or doubles")
    return AutoSettings(
        match, match_format, side, count_to_dict(initial), sha256(raw).hexdigest()
    )


@dataclass(frozen=True)
class AutoClip:
    clip: PublishedClipManifest
    split: str
    start: float
    end: float
    scene: SceneResult
    observed: ObservationClip
    stream: EventStream
    provenance: dict[str, Any]


@dataclass(frozen=True)
class AutoRelease:
    manifest_sha256: str
    dataset_id: str
    video_id: str
    scene_version: int
    clips: tuple[AutoClip, ...]
    windowed: bool = False
    score_gap_before_clip: str | None = None


@dataclass(frozen=True)
class ModelEvents:
    producer: str
    version: str
    sha256: str
    clips: dict[str, Any]

    @classmethod
    def load(cls, path: Path, pin: str, release_pin: str) -> ModelEvents:
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != sha256_value(pin, "model events"):
            raise ValueError("Model events SHA-256 mismatch")
        doc = json_object(raw, "model events")
        if (
            doc.keys()
            != {
                "schema",
                "source_kind",
                "producer",
                "producer_version",
                "manifest_sha256",
                "clips",
            }
            or doc["schema"] != "analytics_model_events_v1"
            or doc["source_kind"] != "model"
            or doc["manifest_sha256"] != release_pin
            or not isinstance(doc["clips"], dict)
        ):
            raise ValueError("Expected a model event stream for the pinned release")
        return cls(doc["producer"], doc["producer_version"], pin, doc["clips"])

    def stream(self, observed: ObservationClip) -> EventStream:
        clip = self.clips[observed.clip_id]
        if (
            clip.keys() - {"input_sha256", "coverage", "events", "confidence"}
            or clip["input_sha256"] != observed.assembly_sha256
        ):
            raise ValueError(
                f"Model event inputs differ from {observed.clip_id} scene assembly"
            )
        events = []
        for row in clip["events"]:
            fields = {
                "source_event_id",
                "frame",
                "kind",
                "status",
                "statistical_eligible",
            }
            optional = {
                "subtype",
                "frame_uncertainty",
                "court_side",
                "confidence",
                "evidence",
            }
            if (
                fields - row.keys()
                or row.keys() - (fields | optional)
                or row["status"] is None
            ):
                raise ValueError("Invalid model event fields")
            uncertainty = row.get("frame_uncertainty", 0)
            if type(uncertainty) is not int or uncertainty < 0:
                raise ValueError(
                    "Model frame uncertainty must be a nonnegative integer"
                )
            events.append(
                StreamEvent(
                    GeometryEvent(
                        row["source_event_id"],
                        row["frame"],
                        row["kind"],
                        row.get("subtype"),
                        uncertainty,
                        row.get("court_side", 0),
                        row["status"],
                    ),
                    row["statistical_eligible"],
                    confidence=row.get("confidence"),
                    evidence=row.get("evidence", {}),
                )
            )
        return EventStream(
            "model",
            self.producer,
            self.version,
            observed.assembly_sha256,
            observed.frames,
            tuple(tuple(bounds) for bounds in clip["coverage"]),
            tuple(events),
            confidence=clip.get("confidence"),
            provenance={"model_events_sha256": self.sha256},
        )


def read_auto_identities(
    directory: Path, pin: str, release_pin: str | None = None
) -> PlayerIdentitySidecars:
    links = directory / "player_identity_links.json"
    raw = links.read_bytes()
    if sha256(raw).hexdigest() != sha256_value(pin, "identity links"):
        raise ValueError("Identity links SHA-256 mismatch")
    doc = json_object(raw, "identity links")
    if doc.get("source") != "auto_link" or "annotation_sha256" in doc:
        raise ValueError("Auto requires source=auto_link player identities")
    if release_pin is not None and doc["base_manifest_sha256"] != release_pin:
        raise ValueError("Auto identity links must bind the pinned release manifest")
    return load_player_identity_sidecars(
        directory / "identity_registry.json",
        links,
        registry_sha256=doc["identity_registry_sha256"],
        links_sha256=pin,
    )


def _load_clip(
    files: _BenchmarkFiles,
    row: dict[str, Any],
    split: str,
    dataset_id: str,
    sidecars: PlayerIdentitySidecars,
    settings: AutoSettings,
    model: ModelEvents | None,
    *,
    pipeline_inputs: bool,
    windowed: bool,
) -> AutoClip:
    clip, start, end, index_path, index = _clip_timeline(files, row, dataset_id)
    identity_provenance = {}
    if pipeline_inputs:
        identity_provenance[IDENTITY_FEATURES_NODE] = identity_feature_reference(
            files.path(index_path).parent, index, require_component_origin=windowed
        )
    observed = read_unlabeled_observations(
        files.root, row, extra_columns=_SCENE_COLUMNS,
        required_scene_version=2 if windowed else None,
        read_ball_support=model is None,
    )
    links = sidecars.per_clip[clip.clip_id]
    arrays = observed.arrays
    track_ids = arrays["player_track_ids"]
    if (
        track_ids.dtype != np.int32
        or track_ids.tolist() != [link["player_track_id"] for link in links]
        or any(
            link["status"] not in ("accepted", "unresolved") or link["frame_intervals"]
            for link in links
        )
    ):
        raise ValueError(
            f"{clip.clip_id}: auto_link identities differ from the observed P axis"
        )
    n = 1 if settings.match_format == "singles" else 2
    scene = SceneResult(
        num_frames=observed.frames,
        fps=observed.fps,
        width=clip.width,
        height=clip.height,
        court_kp=arrays["court_kp"],
        court_vis=arrays["court_vis"],
        player_position=arrays["player_position"],
        player_yaw=arrays["player_yaw"],
        player_track_ids=track_ids,
        player_valid=arrays["player_valid"],
        metadata={"dataset_clip_id": clip.clip_id, "players_per_side": n},
    )
    # Also check the observation shapes when a model stream supplies the contacts.
    if model is not None:
        observed.hitter_scene()
        stream = model.stream(observed)
    else:
        profile = resolve_profile(dataset_id=dataset_id, sport_type=settings.match.to_dict()["rules"]["type"])
        stream = refined_rule_stream(observed, profile, match_format=settings.match_format)
    return AutoClip(
        clip,
        split,
        start,
        end,
        scene,
        observed,
        stream,
        {
            **identity_provenance,
            "clip_json": row["clip_json"],
            "scene_index": row["scene"],
            "scene_assembly": index["artifacts"]["scene_assembly"],
            "source_media": row["cameras"],
            "camera_origins": [
                {
                    key: camera[key]
                    for key in (
                        "camera_id",
                        "offset_sec",
                        "source_fps",
                        "source_frame_start",
                        "source_frame_end",
                    )
                    if key in camera
                }
                for camera in clip.cameras
            ],
            "unlabelable_intervals": [
                {"start": start, "end": end - 1}
                for start, end in coverage_intervals(~stream_coverage(stream))
            ],
        },
    )


def read_auto_release(
    root: Path,
    manifest_pin: str,
    settings: AutoSettings,
    sidecars: PlayerIdentitySidecars,
    model: ModelEvents | None = None,
    *,
    project: Callable[[AutoClip], AutoClip] | None = None,
    development: bool = False,
) -> AutoRelease:
    pin = sha256_value(manifest_pin, "release manifest")
    if sidecars.links["source"] != "auto_link" or "annotation_sha256" in sidecars.links:
        raise ValueError("Auto requires source=auto_link player identities")
    files = _BenchmarkFiles(root, (root / "SHA256SUMS").read_bytes())
    files.check(Path("manifest.json"), pin)
    manifest = files.json(Path("manifest.json"))
    dataset_id, _ = split_clip_id(manifest["benchmark_id"])
    version = manifest["scene_schema_version"]
    windowed = manifest["schema"] == AUTO_WINDOW_RELEASE_SCHEMA
    if (
        dataset_id != "meiji_4cam"
        or windowed and (version != 2 or "splits" in manifest)
        or not windowed and (manifest["schema"] != "tennis_multiview_benchmark_v1" or version not in (4, 5))
    ):
        raise ValueError("Auto ingest requires a pinned Meiji multiview release")
    rows = manifest["clips"]
    ids = {row["clip_id"] for row in rows}
    videos = {split_clip_id(clip_id)[0] for clip_id in ids}
    if (
        not ids
        or len(videos) != 1
        or len(ids) != len(rows)
        or len(ids) != manifest["totals"]["clips"]
    ):
        raise ValueError("Auto ingest requires the complete release for a single video")
    splits = dict.fromkeys(ids, "unassigned") if windowed else _splits(manifest, ids)
    if sidecars.per_clip.keys() != ids or (
        model is not None and model.clips.keys() != ids
    ):
        raise ValueError(
            "Auto identity and event inputs must cover the same clip inventory"
        )
    video_id = next(iter(videos))
    if sidecars.links["identity_scope"] != f"{dataset_id}/{video_id}":
        raise ValueError("Auto identity scope differs from the observed video")
    base_pin = sidecars.links["base_manifest_sha256"]
    pipeline_inputs = base_pin != pin
    if windowed and not pipeline_inputs:
        raise ValueError("Detector windows require pipeline identity feature lineage")
    if (development or project is not None) and (
        windowed or pipeline_inputs or model is not None
    ):
        raise ValueError("Observation replay requires an ordinary benchmark with detached identities")
    score_gap = None
    if development:
        first_test = min(
            row["source_range"]["global_start_sec"]
            for row in rows if splits[row["clip_id"]] == "test"
        )
        rows = [row for row in rows if splits[row["clip_id"]] != "test"]
        following = min(
            (row for row in rows if row["source_range"]["global_start_sec"] >= first_test),
            key=lambda row: row["source_range"]["global_start_sec"],
            default=None,
        )
        score_gap = following["clip_id"] if following is not None else None
    clips = {
        row["clip_id"]: _load_clip(
            files, row, splits[row["clip_id"]], dataset_id, sidecars, settings, model,
            pipeline_inputs=pipeline_inputs,
            windowed=windowed,
        )
        for row in rows
    }
    if pipeline_inputs and base_pin != pipeline_identity_inputs_digest(
        (
            clip_id, clips[clip_id].provenance["clip_json"]["sha256"],
            clips[clip_id].provenance[IDENTITY_FEATURES_NODE],
        )
        for clip_id in sidecars.per_clip
    ):
        raise ValueError("Auto identity inputs digest differs from the observed clip manifests and features")
    ordered = tuple(sorted(clips.values(), key=lambda item: (item.start, item.end, item.clip.clip_id)))
    if windowed and (
        any(not clip.clip.clip_name.startswith("window_") for clip in ordered)
        or any(a.end > b.start for a, b in zip(ordered, ordered[1:], strict=False))
    ):
        raise ValueError("Detector window release requires disjoint SceneResult v2 windows")
    if project is not None:
        ordered = tuple(project(clip) for clip in ordered)
    return AutoRelease(pin, dataset_id, video_id, version, ordered, windowed, score_gap)
