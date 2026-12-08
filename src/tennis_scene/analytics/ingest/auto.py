"""Read release observations and inputs permitted in an automatic statistics run."""

from __future__ import annotations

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
from src.tennis_scene.analytics.point_outcome.auto_point import refined_rule_stream
from src.tennis_scene.analytics.point_outcome.inputs import (
    ObservationClip,
    read_unlabeled_observations,
)
from src.tennis_scene.analytics.profiles import resolve_profile
from src.tennis_scene.evaluation.match import read_match_splits
from src.tennis_scene.generate_dataset.manifest import (
    ClipManifest,
)
from src.tennis_scene.human_annotation.project import (
    MatchSettings,
    count_from_dict,
    count_to_dict,
)
from src.tennis_scene.match_manifest import MatchInventory
from src.tennis_scene.player_identity.sidecars import (
    PlayerIdentitySidecars,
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


def read_settings(path: Path, *, expected_sha256: str | None = None) -> AutoSettings:
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Automatic scoring settings SHA-256 mismatch")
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
        match, match_format, side, count_to_dict(initial), digest
    )


@dataclass(frozen=True)
class AutoClip:
    clip: ClipManifest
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


def _auto_clip(
    clip: ClipManifest,
    observed: ObservationClip,
    split: str,
    start: float,
    end: float,
    sidecars: PlayerIdentitySidecars,
    settings: AutoSettings,
    model: ModelEvents | None,
    provenance: dict[str, Any],
) -> AutoClip:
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
        profile = resolve_profile(
            dataset_id=clip.match_id, sport_type=settings.match.to_dict()["rules"]["type"],
        )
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
            **provenance,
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


def read_auto_match(
    inventory: MatchInventory,
    settings: AutoSettings,
    sidecars: PlayerIdentitySidecars,
    model: ModelEvents | None = None,
) -> AutoRelease:
    layout = inventory.layout
    split_document, splits_sha = read_match_splits(layout)
    if (
        inventory.reference(layout.evaluation_splits_json)["sha256"] != splits_sha
        or model is not None and model.clips.keys() != inventory.clips.keys()
    ):
        raise ValueError("Automatic input inventory differs from the match")
    splits = split_document.assignments()
    clips = []
    versions = set()
    for clip_id in inventory.clips:
        clip = inventory.clip_manifest(clip_id)
        clip_record = inventory.reference(clip.manifest_path)
        timeline = inventory.read_json(clip.manifest_path)
        base, index = inventory.scene_index(clip_id)
        assembly = index["artifacts"]["scene_assembly"]
        versions.add(assembly["version"])
        index_record = {
            **inventory.reference(base / "scene.json"),
            "source_sha256": index["source_sha256"],
            "revision": index["revision"],
        }
        observed = read_unlabeled_observations(
            layout.root,
            {"clip_id": clip_id, "frames": clip.num_frames, "fps": clip.fps, "scene": index_record},
            extra_columns=_SCENE_COLUMNS,
            read_ball_support=model is None,
        )
        media = [
            {
                **inventory.reference(clip.media_path(camera)), "camera_id": camera,
                "fps": clip.fps, "num_frames": clip.num_frames,
            }
            for camera in clip.camera_ids
        ]
        clips.append(
            _auto_clip(
                clip, observed, splits[clip.clip_name], timeline["global_start_sec"],
                timeline["global_end_sec"], sidecars, settings, model,
                {
                    "clip_json": clip_record,
                    "scene_index": index_record,
                    "scene_assembly": assembly,
                    "source_media": media,
                },
            )
        )
    if len(versions) != 1:
        raise ValueError("Automatic observations require a consistent scene assembly schema")
    ordered = tuple(sorted(clips, key=lambda item: (item.start, item.end, item.clip.clip_id)))
    return AutoRelease(inventory.manifest_sha256, layout.match_id, layout.match_id, versions.pop(), ordered)
