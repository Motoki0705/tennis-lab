"""Read one identity condition and the frozen, score-free V6 observations."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.hitter import HitterScene
from src.tennis_scene.analytics.hitter_v4 import FileRef
from src.tennis_scene.analytics.identity.pairs import (
    IdentitySpan,
    sidecar_identity_spans,
)
from src.tennis_scene.analytics.ingest.v4_reader import V4Clip, V4Release, read_v4
from src.tennis_scene.analytics.point_outcome.inputs import (
    read_observations,
    read_unlabeled_observations,
)
from src.tennis_scene.ball_events.observations import PLAYER_LANDMARKS, PlayerEvidence
from src.tennis_scene.player_identity.export import (
    LINKS_FILE,
    REGISTRY_FILE,
    identity_link_settings,
)
from src.tennis_scene.player_identity.linking_config import PlayerIdentityLinkingConfig
from src.tennis_scene.player_identity.meiji_tracking_inputs import AUTO_LINK_INPUTS_FILE
from src.tennis_scene.player_identity.sidecars import (
    PlayerIdentitySidecars,
    load_player_identity_sidecars,
)
from src.tennis_scene.player_identity.tracking_sidecars import (
    validate_published_auto_links,
)

IdentityCondition = Literal["gt_id", "match_default"]
IDENTITY_CONDITIONS: tuple[IdentityCondition, ...] = ("gt_id", "match_default")
RELEASE_ID = "meiji_4cam/multiview-v6"
SPLIT_COUNTS = {"train": 47, "val": 11, "test": 11}


@dataclass(frozen=True, slots=True)
class IdentityInput:
    condition: IdentityCondition
    sidecars: PlayerIdentitySidecars
    pins: dict[str, str]


@dataclass(frozen=True, slots=True)
class FrozenWindow:
    timeline: V4Clip
    scene: HitterScene
    identities: list[IdentitySpan]
    placed: NDArray[np.bool_] | None
    pins: dict[str, str]


@dataclass(frozen=True, slots=True)
class FrozenInputs:
    root: Path
    manifest: dict[str, Any]
    release: V4Release

    @classmethod
    def read(cls, root: Path, manifest_sha256: str) -> FrozenInputs:
        root = root.resolve(strict=True)
        manifest = FileRef(root / "manifest.json", manifest_sha256).read_json()
        if (
            manifest.get("benchmark_id") != RELEASE_ID
            or manifest.get("pilot") is not False
        ):
            raise ValueError(
                "Player observations require the published Meiji V6 release"
            )
        release = read_v4(
            root,
            manifest_sha256=manifest_sha256,
            allow_scene_v5=True,
            verify_scene_exports=False,
        )
        if (
            release.scene_schema_version != 5
            or release.video_id != "video_000"
            or Counter(clip.split for clip in release.clips) != SPLIT_COUNTS
        ):
            raise ValueError(
                "Player observations require the fixed Meiji V6 video and splits"
            )
        return cls(root, manifest, release)

    def identity(
        self, condition: IdentityCondition, *, auto_binding_sha256: str | None = None
    ) -> IdentityInput:
        if condition == "gt_id" and auto_binding_sha256 is None:
            fields = self.manifest["player_identities"]
            registry = FileRef.from_manifest(self.root, fields["identity_registry"])
            links = FileRef.from_manifest(self.root, fields["player_identity_links"])
            pins = {}
        elif condition == "match_default" and auto_binding_sha256 is not None:
            root = (
                self.root.with_name("multiview-v6-identity")
                / self.release.manifest_sha256
                / "match_default"
            ).resolve(strict=True)
            binding = FileRef(root / "binding.json", auto_binding_sha256).read_json()
            tracking = {
                row["clip_id"]: row["tracking"]["sha256"]
                for row in self.manifest["clips"]
            }
            if (
                binding["manifest_sha256"] != self.release.manifest_sha256
                or binding["tracking_sha256"] != tracking
            ):
                raise ValueError(
                    "Automatic identity binding disagrees with the V6 manifest"
                )
            files = binding["files"]
            registry = FileRef.from_manifest(
                root, {"path": REGISTRY_FILE, "sha256": files[REGISTRY_FILE]}
            )
            links = FileRef.from_manifest(
                root, {"path": LINKS_FILE, "sha256": files[LINKS_FILE]}
            )
            pins = {
                "auto_binding": auto_binding_sha256,
                "auto_link_inputs": files[AUTO_LINK_INPUTS_FILE],
            }
        else:
            raise ValueError(
                "Supply the binding SHA-256 only for match_default identities"
            )

        sidecars = load_player_identity_sidecars(
            registry.path,
            links.path,
            registry_sha256=registry.sha256,
            links_sha256=links.sha256,
        )
        source = "annotation" if condition == "gt_id" else "auto_link"
        if (
            sidecars.links["source"] != source
            or sidecars.registry["identity_scope"]
            != f"{self.release.dataset_id}/{self.release.video_id}"
            or sidecars.per_clip.keys() != {clip.clip_id for clip in self.release.clips}
        ):
            raise ValueError(f"Identity source or inventory disagrees with {condition}")
        if condition == "match_default":
            link_data: Mapping[str, Any] = sidecars.links
            settings = identity_link_settings(
                PlayerIdentityLinkingConfig.preset("match_default")
            )
            if (
                link_data.get("identity_inputs_sha256") != pins["auto_link_inputs"]
                or link_data.get("settings") != settings
                or any(
                    row["status"] not in ("accepted", "unresolved")
                    for rows in sidecars.per_clip.values()
                    for row in rows
                )
            ):
                raise ValueError(
                    "Expected the published match_default links and input receipt"
                )
            receipt = FileRef.from_manifest(
                links.path.parent,
                {
                    "path": AUTO_LINK_INPUTS_FILE,
                    "sha256": pins["auto_link_inputs"],
                },
            )
            validate_published_auto_links(
                sidecars,
                receipt.path,
                self.root / "manifest.json",
                manifest_sha256=self.release.manifest_sha256,
            )
        return IdentityInput(
            condition,
            sidecars,
            {
                **pins,
                "identity_registry": registry.sha256,
                "identity_links": links.sha256,
            },
        )

    def windows(
        self, identity: IdentityInput, *, with_wrists: bool = True
    ) -> Iterator[FrozenWindow]:
        rows = {row["clip_id"]: row for row in self.manifest["clips"]}
        clips = sorted(
            self.release.clips, key=lambda clip: (clip.global_start_sec, clip.clip_id)
        )
        for clip in clips:
            row = rows[clip.clip_id]
            placed = None
            if with_wrists:
                observed = read_unlabeled_observations(
                    self.root,
                    row,
                    extra_columns=("player_smpl_valid",),
                    required_scene_version=2,
                )
                scene = observed.hitter_scene()
                mask = observed.arrays["player_smpl_valid"]
                if mask.shape != (4, observed.frames) or mask.dtype != np.bool_:
                    raise ValueError(f"{clip.clip_id}: invalid body-placement mask")
                placed = mask
            else:
                observed = read_observations(
                    self.root,
                    row,
                    with_players=False,
                    extra_columns=(
                        "player_position",
                        "player_valid",
                        "player_track_ids",
                    ),
                )
                arrays = observed.arrays
                shape = (4, observed.frames, len(PLAYER_LANDMARKS))
                positions = np.zeros((*shape, 3), dtype=np.float32)
                valid = np.zeros(shape, dtype=np.bool_)
                roots = arrays["player_position"]
                root_mask = arrays["player_valid"]
                if (
                    roots.shape != (*shape[:2], 3)
                    or roots.dtype != np.float32
                    or root_mask.shape != shape[:2]
                    or root_mask.dtype != np.bool_
                ):
                    raise ValueError(f"{clip.clip_id}: invalid player root arrays")
                positions[:, :, 0] = roots
                valid[:, :, 0] = root_mask
                scene = HitterScene(
                    arrays["ball_3d"],
                    arrays["ball_3d_valid"],
                    PlayerEvidence(positions, valid, arrays["player_track_ids"]),
                    observed.fps,
                )
            ids = scene.players.track_ids
            if ids is None or len(ids) != 4:
                raise ValueError(f"{clip.clip_id}: invalid doubles P axis")
            yield FrozenWindow(
                clip,
                scene,
                sidecar_identity_spans(
                    clip.clip_id, observed.frames, ids.tolist(), identity.sidecars
                ),
                placed,
                {
                    "clip": row["clip_json"]["sha256"],
                    "scene_index": row["scene"]["sha256"],
                    "scene_assembly": observed.assembly_sha256,
                    "event_detection": row["ball_events"]["component"]["sha256"],
                    "event_annotation": row["ball_events"]["annotation_sha256"],
                },
            )
