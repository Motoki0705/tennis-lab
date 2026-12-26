"""Discover pose datasets and serve bounded overlays without running inference."""

from __future__ import annotations

from collections import Counter, OrderedDict
from pathlib import Path
from threading import RLock
from typing import Any

from src.tasks.ball_detection.data.datasets.reader import BallDataset, CameraClip
from src.tasks.player_detection.annotation.pose.reader import PlayerPoseStore
from src.utils.data.verification import file_version

from .readers import frame_people, raw_people

STATUS_LABELS = {
    "approved": "採用済み",
    "needs_review": "要確認",
    "pose_pending": "姿勢生成待ち",
    "review_pending": "レビュー待ち",
    "not_generated": "未生成",
    "skipped": "対象外",
    "failed": "生成エラー",
}


class PlayerSource:
    def __init__(self, directory: Path, data_root: Path) -> None:
        self.path = directory / "manifest.json"
        self.stamp = file_version(self.path)
        self.reader = PlayerPoseStore.open(directory, data_root)
        self.entries = self.reader.clips
        self.statuses: dict[str, dict[str, Any]] = {}
        for clip_id, entry in self.entries.items():
            status = entry["pose_status"]
            status = {
                "tracking_pending": "not_generated",
                "reuse_pending": "not_generated",
                "pose_failed": "failed",
                "tracking_failed": "failed",
            }.get(status, status)
            if status not in STATUS_LABELS:
                raise ValueError(f"Unknown player pose status: {status}")
            if status == "approved" and "raw_kind" not in entry:
                raise ValueError("Approved pose lacks raw tracking")
            self.statuses[clip_id] = {
                "status": status,
                "label": STATUS_LABELS[status],
                "reviewed_available": status == "approved",
                "raw_available": "raw_kind" in entry,
                "raw_kind": entry.get("raw_kind"),
                "reason": entry.get("reason", ""),
            }
        self.lock = RLock()
        self.cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self.cache_bytes = 0

    def status(self, clip_id: str) -> dict[str, Any]:
        self._unchanged()
        return dict(
            self.statuses.get(
                clip_id,
                {
                    "status": "not_generated",
                    "label": "未生成",
                    "reviewed_available": False,
                    "raw_available": False,
                    "reason": "outside_pose_campaign",
                },
            )
        )

    def _unchanged(self) -> None:
        if file_version(self.path) != self.stamp:
            raise ValueError(
                "Player dataset changed, refresh the catalog before continuing"
            )

    def arrays(
        self, public: BallDataset, clip: CameraClip, mode: str
    ) -> dict[str, Any]:
        with self.lock:
            self._unchanged()
            clip_id = clip.metadata.clip_id
            entry = self.entries[clip_id]
            paths = (*self.reader.paths(entry), clip[0].image.path)
            versions = tuple(file_version(path) for path in paths)
            key = (public, clip_id, mode, versions)
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            bundle = self.reader.observations(clip_id, camera=clip)
            if versions != tuple(file_version(path) for path in paths):
                raise ValueError("Player inputs changed while reading")
            data: dict[str, Any] | None = (
                raw_people(bundle.raw) if mode == "raw" else bundle.adopted
            )
            if data is None:
                raise ValueError("Reviewed poses are unavailable")
            size = sum(array.nbytes for array in data.values())
            budget = 128 * 1024 * 1024
            while self.cache and (
                len(self.cache) >= 2 or self.cache_bytes + size > budget
            ):
                _, old = self.cache.popitem(last=False)
                self.cache_bytes -= sum(array.nbytes for array in old.values())
            if size <= budget:
                self.cache[key] = data
                self.cache_bytes += size
            return data


class PlayerCatalog:
    def __init__(self, data_root: Path, project_root: Path) -> None:
        self.data_root = data_root
        self.sources: dict[str, PlayerSource] = {}
        self.descriptions: list[dict[str, Any]] | None = None

    def discover(self) -> list[dict[str, Any]]:
        if self.descriptions is not None:
            return self.descriptions
        descriptions = []
        for path in sorted(
            (self.data_root / "player_detection").glob("poses-*/manifest.json")
        ):
            identity = f"players/{path.parent.name}"
            try:
                source = PlayerSource(path.parent, self.data_root)
                self.sources[identity] = source
                descriptions.append(
                    {
                        "id": identity,
                        "label": path.parent.name,
                        "ball_dataset": source.reader.dataset.dataset,
                        "available": True,
                        "clips": len(source.entries),
                        "reviewed_clips": sum(
                            status["reviewed_available"]
                            for status in source.statuses.values()
                        ),
                        "raw_clips": sum(
                            status["raw_available"]
                            for status in source.statuses.values()
                        ),
                        "status_counts": dict(
                            Counter(
                                status["status"] for status in source.statuses.values()
                            )
                        ),
                    }
                )
            except (OSError, ValueError, KeyError, TypeError) as error:
                descriptions.append(
                    {
                        "id": identity,
                        "label": path.parent.name,
                        "available": False,
                        "error": str(error),
                    }
                )
        self.descriptions = descriptions
        return descriptions

    def source(self, identity: str) -> PlayerSource:
        self.discover()
        if identity not in self.sources:
            raise ValueError(f"Unknown or unavailable player dataset: {identity}")
        return self.sources[identity]

    def preview(
        self,
        identity: str,
        public: BallDataset,
        clip_id: str,
        start: int,
        count: int,
        mode: str,
        *,
        camera: CameraClip | None = None,
    ) -> dict[str, Any]:
        if mode not in {"reviewed", "raw"}:
            raise ValueError("Player mode must be reviewed or raw")
        clip = public.read_clip(clip_id) if camera is None else camera
        if clip.metadata != public.metadata(clip_id):
            raise ValueError("Player and image clip identities differ")
        if not 1 <= count <= 64 or start < 0 or start + count > len(clip):
            raise ValueError("Player preview range is outside the clip")
        source = self.source(identity)
        if public.dataset != source.reader.dataset.dataset:
            raise ValueError("Player and public image sources differ")
        status = source.status(clip_id)
        available = status[
            "reviewed_available" if mode == "reviewed" else "raw_available"
        ]
        data = source.arrays(public, clip, mode) if available else None
        breaks = [sample.break_before for sample in clip]
        return {
            "dataset": identity,
            "clip_id": clip_id,
            "mode": mode,
            **status,
            "available": available,
            "items": [
                {
                    "index": index,
                    "people": frame_people(data, index, breaks)
                    if data is not None
                    else [],
                }
                for index in range(start, start + count)
            ],
        }
