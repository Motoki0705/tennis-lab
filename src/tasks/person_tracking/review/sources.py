"""Explicit readers for reviewed poses and current component stores."""

from __future__ import annotations

import json
import math
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, cast

import av
import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.data.datasets.reader import CameraClip
from src.tasks.player_association.evaluation.labels import ClipLabels
from src.tasks.player_detection.annotation.pose.reader import PlayerPoseStore
from src.tennis_scene.pipeline.storage.codec import unpack_value
from src.tennis_scene.pipeline.storage.scene_index import (
    assert_current_component_lineage,
    has_scene_index_schema,
    read_component_descriptor,
)
from src.tennis_scene.pipeline.storage.scene_source import scene_videos
from src.utils.checksum import dual_sha256
from src.utils.configuration import PathResolver, PathRole
from src.utils.data.verification import FileVersion, file_version

from .model import ReviewSequence

# The contracts that person_tracking and player_selection publish now. A unit test
# compares them with the components, so a new version cannot leave this reader behind.
TRACKS_CONTRACT = ("person_tracks", 7)
SELECTION_CONTRACT = ("selected_player_tracks", 3)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def contained_file(root: Path, fragment: str) -> Path:
    relative = Path(fragment)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Artifact path escapes its declared directory: {fragment}")
    return path


@dataclass(frozen=True)
class CheckedFile:
    path: Path
    sha256: str
    identity: tuple[int, int, int, int, int]

    @classmethod
    def open(cls, path: Path, expected: str | None = None) -> CheckedFile:
        before = cls._identity(path)
        actual = dual_sha256(path)
        if expected is not None and actual != expected:
            raise ValueError(f"File checksum differs from the saved provenance: {path}")
        after = cls._identity(path)
        if before != after:
            raise ValueError(
                f"Review source changed during checksum verification: {path}"
            )
        item = cls(path, actual, after)
        return item

    @staticmethod
    def _identity(path: Path) -> tuple[int, int, int, int, int]:
        stat = path.stat()
        return (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )

    def unchanged(self) -> None:
        if self._identity(self.path) != self.identity:
            raise ValueError(
                f"Review source changed while the viewer was open: {self.path}"
            )

    def record(self) -> dict[str, str]:
        return {"path": str(self.path), "sha256": self.sha256}


class StoredJpegFrames:
    def __init__(self, clip: CameraClip, versions: dict[Path, FileVersion]) -> None:
        self.clip, self.versions = clip, versions

    def unchanged(self) -> None:
        if any(
            file_version(path) != version for path, version in self.versions.items()
        ):
            raise ValueError("Pose review source changed while the viewer was open")

    def read(self, frame: int) -> NDArray[np.uint8]:
        self.unchanged()
        image: NDArray[np.uint8] = self.clip[frame].image.read_bgr()
        self.unchanged()
        return image


class VideoFrames:
    """Validate exact RGB hash, dimensions and decoded PTS once; seek by real PTS."""

    def __init__(self, source: dict[str, Any], resolver: PathResolver) -> None:
        self.path = resolver.validate(PathRole.DATA, Path(source["path"]))
        self.file = CheckedFile.open(self.path, str(source["sha256"]))
        pts = []
        with av.open(str(self.path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "SLICE"
            stream.codec_context.thread_count = 2
            if stream.time_base is None or stream.average_rate is None:
                raise ValueError("Source video has no actual time base / frame rate")
            self.time_base = str(stream.time_base)
            if not math.isclose(
                float(stream.average_rate), float(source["fps"]), rel_tol=1e-5
            ):
                raise ValueError(
                    "Decoded source frame rate differs from its declaration"
                )
            for frame in container.decode(stream):
                if frame.pts is None or str(frame.time_base) != self.time_base:
                    raise ValueError("Source frames must retain actual consistent PTS")
                if (frame.width, frame.height) != (source["width"], source["height"]):
                    raise ValueError(
                        "Decoded source dimensions differ from the tracking source"
                    )
                pts.append(frame.pts)
        self.file.unchanged()
        if len(pts) != source["num_frames"]:
            raise ValueError(
                "Decoded source frame count differs from the tracking source"
            )
        self.pts = np.asarray(pts, np.int64)
        if (np.diff(self.pts) <= 0).any():
            raise ValueError("Decoded source PTS must be strictly increasing")
        self._frames: OrderedDict[int, NDArray[np.uint8]] = OrderedDict()
        self._lock = Lock()

    def read(self, frame: int) -> NDArray[np.uint8]:
        self.file.unchanged()
        if not 0 <= frame < len(self.pts):
            raise IndexError(frame)
        with self._lock:
            if frame not in self._frames:
                self._frames[frame] = self._decode(frame)
                if len(self._frames) > 8:
                    self._frames.popitem(last=False)
            self._frames.move_to_end(frame)
            self.file.unchanged()
            return self._frames[frame]

    def _decode(self, frame: int) -> NDArray[np.uint8]:
        expected = int(self.pts[frame])
        with av.open(str(self.path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "SLICE"
            stream.codec_context.thread_count = 2
            container.seek(expected, stream=stream, backward=True)
            for decoded in container.decode(stream):
                if decoded.pts == expected:
                    image = cast(NDArray[np.uint8], decoded.to_ndarray(format="bgr24"))
                    self.file.unchanged()
                    return image
                if decoded.pts is not None and decoded.pts > expected:
                    break
        raise ValueError(
            f"Could not decode exact source PTS {expected} for frame {frame}"
        )


class PoseSource:
    """Review a source-specific pose publication without the generation campaign."""

    def __init__(self, directory: Path, resolver: PathResolver) -> None:
        directory = resolver.validate(PathRole.DATA, directory)
        self.manifest_file = CheckedFile.open(
            contained_file(directory, "manifest.json")
        )
        self.reader = PlayerPoseStore.open(directory, resolver.roots.data_root)
        self.manifest_file.unchanged()
        self.records: dict[str, dict[str, Any]] = {}
        for clip_id, entry in self.reader.clips.items():
            key = "pose:" + clip_id.replace("/", "+")
            status = entry["pose_status"]
            available = "raw_kind" in entry
            if status == "approved" and not available:
                raise ValueError("Approved pose lacks raw tracking")
            self.records[key] = dict(
                key=key,
                clip_id=clip_id,
                camera_id=entry["camera_id"] or "single_view",
                source=entry["source"],
                split=entry["split"],
                family="Player pose",
                available=available,
                frame_count=entry["frame_count"],
                status=status,
                reason=None if available else "raw未生成 / " + status,
            )

    def catalog(self) -> dict[str, Any]:
        self.manifest_file.unchanged()
        return {
            "name": self.reader.directory.name,
            "clips": len(self.records),
            "available": sum(r["available"] for r in self.records.values()),
            "status_counts": dict(Counter(r["status"] for r in self.records.values())),
            "description": "選別前は全人物の実観測です。採用結果にはレビューで選んだ選手の姿勢を表示します。",
            "records": list(self.records.values()),
        }

    def load(self, key: str) -> ReviewSequence:
        record = self.records[key]
        if not record["available"]:
            raise ValueError(record["reason"])
        self.manifest_file.unchanged()
        clip_id = record["clip_id"]
        entry = self.reader.clips[clip_id]
        clip = self.reader.dataset.read_clip(clip_id)
        paths = (*self.reader.paths(entry), clip[0].image.path)
        frames = StoredJpegFrames(clip, {path: file_version(path) for path in paths})
        result = self.reader.observations(clip_id, camera=clip)
        self.manifest_file.unchanged()
        frames.unchanged()
        generation = result.generation
        arrays = result.raw
        observed = arrays["detection_rows"] >= 0
        intervals = (
            tuple(result.review["segments"]) if result.review is not None else ()
        )
        selected = None
        if result.adopted is not None:
            selected = np.zeros_like(observed)
            lookup = {int(track): row for row, track in enumerate(arrays["track_ids"])}
            for interval in intervals:
                if interval["role"] == "player":
                    row = lookup[interval["raw_track_id"]]
                    span = slice(interval["start_frame"], interval["stop_frame"])
                    selected[row, span] = observed[row, span]
        metadata = {
            "family": record["family"],
            "source": record["source"],
            "split": record["split"],
            "tracking_profile": generation["tracking_profile"],
            "status": entry["pose_status"],
            "raw_kind": entry["raw_kind"],
            "selection_kind": "gpt_interval" if selected is not None else "unavailable",
            "selection_note": "採用した選手の実観測と関節点を表示します。"
            if selected is not None
            else "ID区間は未採用です。",
            "synthetic_note": "rawの関節点は記録されていません。人物枠と追跡IDのみ表示します。"
            if entry["raw_kind"] == "boxes"
            else "rawには人物枠と関節点が記録されています。",
            "label_note": "承認は匿名選手ID区間の採用を表し、bbox・poseの精度は保証しません。",
            "reference": None,
            "saved_link_candidates": generation["link_candidates"],
            "provenance": {
                "manifest": self.manifest_file.record(),
                "ball_dataset": self.reader.manifest["ball_dataset"],
                "clip": entry,
            },
            "schema": "Player pose",
        }
        return ReviewSequence(
            key,
            clip_id,
            str(record["camera_id"]),
            clip.metadata.image_size[0],
            clip.metadata.image_size[1],
            arrays["frame_index"],
            arrays["pts"],
            str(clip.time_base),
            arrays["track_ids"],
            arrays["boxes"],
            observed,
            arrays["detection_rows"],
            tuple(tuple(ids) for ids in generation["source_track_ids"]),
            None,
            None,
            selected,
            None,
            intervals,
            None,
            metadata,
            frames,
            raw_keypoints=arrays.get("keypoints"),
            adopted=result.adopted,
        )


class ComponentStore:
    def __init__(
        self,
        directory: Path,
        resolver: PathResolver,
        references: dict[str, tuple[ClipLabels, CheckedFile]],
    ) -> None:
        self.directory, self.resolver, self.references = directory, resolver, references
        self.index_file = CheckedFile.open(directory / "scene.json")
        self.document = read_json(self.index_file.path)
        if not has_scene_index_schema(self.document):
            raise ValueError("Unsupported component scene index")
        self.source = self.document["source"]
        self.source_videos = {
            video["camera_id"]: video for video in scene_videos(directory, self.source)
        }
        self.records = {}
        for node, reference in self.document["artifacts"].items():
            if not node.startswith("person_tracking/"):
                continue
            camera = node.partition("/")[2]
            if camera not in self.source_videos:
                raise ValueError("Tracking camera has no declared source RGB")
            supported = (reference["schema"], reference["version"]) == TRACKS_CONTRACT
            key = f"component:{self.index_file.sha256[:16]}:{camera}"
            self.records[key] = {
                "key": key,
                "clip_id": self.source["clip_id"],
                "camera_id": camera,
                "source": "meiji"
                if self.source["clip_id"].startswith("video_")
                else "component_store",
                "split": "固定評価artifact",
                "family": "Component store / person_tracks",
                "available": supported,
                "frame_count": self.source_videos[camera]["num_frames"],
                "status": f"v{reference['version']} saved"
                if supported
                else f"unsupported v{reference['version']}",
                "reason": None
                if supported
                else f"この画面が読むのは{TRACKS_CONTRACT[0]} v{TRACKS_CONTRACT[1]}だけです。別の版は暗黙変換しません。",
                "node": node,
            }
        if not self.records:
            raise ValueError("Store has no published person_tracking artifact")

    def catalog(self) -> dict[str, Any]:
        self.index_file.unchanged()
        return {
            "name": f"Component · {self.source['clip_id']}",
            "clips": 1,
            "available": sum(record["available"] for record in self.records.values()),
            "description": "保存済みcamera別tracking。実観測と保存GSIを別maskで表示。対応しない版は理由付きで列挙します。",
            "status_counts": {},
            "records": list(self.records.values()),
        }

    def payload(self, node: str) -> tuple[dict[str, Any], dict[str, Any]]:
        reference = self.document["artifacts"][node]
        assert_current_component_lineage(
            self.document, self.directory, {node: reference}
        )
        descriptor = read_component_descriptor(
            self.directory,
            reference,
            node=node,
            source_sha256=self.document["source_sha256"],
        )
        location = contained_file(self.directory, reference["path"]).parent
        payload = unpack_value(descriptor["payload"], location, descriptor["arrays"])
        if not isinstance(payload, dict):
            raise ValueError("Component tracking requires a structured payload")
        return payload, descriptor

    def load(self, key: str) -> ReviewSequence:
        self.index_file.unchanged()
        record = self.records[key]
        if not record["available"]:
            raise ValueError(str(record["reason"]))
        node, camera = str(record["node"]), str(record["camera_id"])
        raw, descriptor = self.payload(node)
        source = self.source_videos[camera]
        if (
            raw["camera_id"] != camera
            or raw["observed"].shape[1] != source["num_frames"]
        ):
            raise ValueError("Tracking camera/timeline differs from its source video")
        images = VideoFrames(source, self.resolver)
        evidence, reconstruction = raw["evidence"], raw["reconstruction"]
        if reconstruction is not None and not np.array_equal(
            reconstruction["observed"], raw["observed"]
        ):
            raise ValueError(
                "Reconstruction observation mask differs from the raw tracking"
            )
        selected, group_ids = None, None
        selection_note = "コート選別の保存artifactなし。選手/非選手は未判定です。"
        selection_node = f"player_selection/{camera}"
        selection_kind = "unavailable"
        if selection_node in self.document["artifacts"]:
            selection_ref = self.document["artifacts"][selection_node]
            if (
                selection_ref["schema"],
                selection_ref["version"],
            ) != SELECTION_CONTRACT:
                raise ValueError(
                    f"Selection must use the current {SELECTION_CONTRACT[0]} v{SELECTION_CONTRACT[1]} contract"
                )
            selection, selection_descriptor = self.payload(selection_node)
            if (
                selection_descriptor["dependencies"]["tracks"]
                != self.document["artifacts"][node]
                or not np.array_equal(selection["raw_track_ids"], raw["track_ids"])
                or selection["camera_id"] != camera
            ):
                raise ValueError(
                    "Selection belongs to a different raw tracking artifact"
                )
            selected = selection["selected"]
            group_ids = np.full(raw["observed"].shape, -1, np.int64)
            origins, group = selection["origin_rows"], selection["tracks"]
            if (
                origins.shape != group["observed"].shape
                or not np.array_equal(origins >= 0, group["observed"])
                or (origins < -1).any()
                or (origins >= len(raw["track_ids"])).any()
            ):
                raise ValueError("Court group origins differ from saved observations")
            groups, frames = np.nonzero(group["observed"])
            raw_rows = origins[groups, frames]
            if not selected[raw_rows, frames].all() or not np.array_equal(
                group["boxes_xyxy"][groups, frames], raw["boxes_xyxy"][raw_rows, frames]
            ):
                raise ValueError("Court group must preserve the original selected box")
            group_ids[raw_rows, frames] = group["track_ids"][groups]
            selection_kind = "court_candidate"
            selection_note = "保存済みコート選別の候補mask。group IDはraw tracker IDと別です。選手GTではありません。"
        label, label_record = None, None
        if self.source["clip_id"] in self.references:
            label, label_file = self.references[self.source["clip_id"]]
            label_file.unchanged()
            if label.num_frames != source["num_frames"] or camera not in label.cameras:
                raise ValueError(
                    "Partial reference camera/frame axes differ from the declared source"
                )
            label_record = label_file.record()
        settings = descriptor["identity"]["settings"]
        profile = settings.get("profile")
        metadata = {
            "family": record["family"],
            "source": record["source"],
            "split": record["split"],
            "tracking_profile": profile,
            "status": "固定評価artifact / 現行の契約",
            "selection_kind": selection_kind,
            "selection_note": selection_note,
            "synthetic_note": "GSI補間は保存reconstruction maskだけを橙破線で表示。実観測/ラベル/選別へ追加しません。"
            if reconstruction is not None
            else "補間boxの保存なし。欠測を埋めません。",
            "label_note": "部分参照は保存観測boxの人物ラベル。未検出人物のrecallを保証しません。raw IDへ自動対応させません。"
            if label is not None
            else "参照ラベル未指定。未被覆を負例やGTに変換しません。",
            "reference": None
            if label is None
            else {
                "boxes": len(label.cameras[camera].frames),
                "provenance": label.provenance,
                "binding": "明示指定したclip/camera/frame。ラベルには独立RGB hashがありません。",
            },
            "saved_link_candidates": raw["offline_link_candidates"],
            "schema": f"{TRACKS_CONTRACT[0]} v{TRACKS_CONTRACT[1]}",
            "provenance": {
                "index": self.index_file.record(),
                "descriptor": {
                    "path": str(
                        self.directory / self.document["artifacts"][node]["path"]
                    ),
                    "sha256": self.document["artifacts"][node]["sha256"],
                },
                "source_video": images.file.record(),
                "source_sha256": self.document["source_sha256"],
                "origin": descriptor["provenance"],
                "reference_labels": label_record,
            },
        }
        return ReviewSequence(
            key,
            str(self.source["clip_id"]),
            camera,
            int(source["width"]),
            int(source["height"]),
            np.arange(int(source["num_frames"]), dtype=np.int64),
            images.pts,
            images.time_base,
            np.array(raw["track_ids"], copy=True),
            np.array(raw["boxes_xyxy"], copy=True),
            np.array(raw["observed"], copy=True),
            None
            if evidence is None
            else np.array(evidence["detection_rows"], copy=True),
            tuple(tuple(ids) for ids in raw["source_track_ids"]),
            None
            if reconstruction is None
            else np.array(reconstruction["boxes"], copy=True),
            None
            if reconstruction is None
            else np.array(reconstruction["interpolated"], copy=True),
            None if selected is None else np.array(selected, copy=True),
            group_ids,
            (),
            label,
            metadata,
            images,
        )
