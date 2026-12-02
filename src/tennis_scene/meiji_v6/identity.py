"""Bind GT rows and detached automatic links to the reconstructed player axes."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.meiji_v6.inputs import (
    MANIFEST,
    V5_MANIFEST_SHA256,
    FileChecks,
    read_published_tracking,
    regular_file,
    sha256_file,
)
from src.tennis_scene.player_identity.export import (
    GALLERY_FILE,
    LINKS_FILE,
    REGISTRY_FILE,
    identity_link_settings,
)
from src.tennis_scene.player_identity.gallery import load_identity_gallery
from src.tennis_scene.player_identity.linking_config import (
    CLIP_CACHED,
    PlayerIdentityLinkingConfig,
)
from src.tennis_scene.player_identity.meiji_benchmark import (
    IDENTITY_SCOPE,
    LINKS_PATH,
    REGISTRY_PATH,
)
from src.tennis_scene.player_identity.meiji_tracking_inputs import AUTO_LINK_INPUTS_FILE
from src.tennis_scene.player_identity.sidecars import (
    PlayerIdentitySidecars,
    load_player_identity_sidecars,
)
from src.tennis_scene.player_identity.tracking_sidecars import (
    TrackingPins,
    annotation_tracking_pins,
    read_reviewed_annotation,
    tracking_pins,
    validate_published_auto_links,
    write_tracking_annotation_sidecars,
)
from src.tennis_scene.player_identity_schema import (
    PLAYER_IDENTITY_STATUSES,
    validate_player_identity_rows,
)
from src.tennis_scene.schema import SceneResult, validate_scene_result_arrays
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

TRACKING_ANNOTATION_PATH = LINKS_PATH.with_name("gt_cross_clip.json")


@dataclass(frozen=True)
class GroundTruth:
    path: Path
    sha256: str
    visual_review_sha256: str
    document: dict[str, Any]

    @classmethod
    def read(cls, path: Path, sha256: str, *, visual_review_sha256: str) -> GroundTruth:
        if path.name == LINKS_FILE:
            raise ValueError(
                "Cannot use a previous player_identity_links document as V6 GT"
            )
        document = read_reviewed_annotation(
            path, sha256, visual_review_sha256=visual_review_sha256
        )
        return cls(path, sha256, visual_review_sha256, document)

    def verify_tracking(self, expected: TrackingPins) -> None:
        actual = annotation_tracking_pins(self.document)
        if actual != expected:
            changed = sorted(
                clip
                for clip in actual.keys() | expected.keys()
                if actual.get(clip) != expected.get(clip)
            )
            raise ValueError(
                f"V6 GT tracking references differ from T2: {', '.join(changed)}"
            )

    def release_reference(self) -> dict[str, str]:
        return {
            "path": TRACKING_ANNOTATION_PATH.as_posix(),
            "sha256": self.sha256,
            "visual_review_sha256": self.visual_review_sha256,
        }

    def promote(
        self, scene: SceneResult, sidecars: PlayerIdentitySidecars
    ) -> SceneResult:
        clip = scene.metadata["dataset_clip_id"]
        registry = self.document["registry_ids"]
        entry = self.document["clips"][clip.split("/")[1]]
        if entry["num_frames"] != scene.num_frames:
            raise ValueError(
                f"V6 GT timeline differs from the reconstructed scene: {clip}"
            )
        rows = validate_player_identity_rows(
            entry["per_player"],
            registry,
            location=f"V6 GT {clip}",
            frames=scene.num_frames,
        )
        if (
            scene.schema_version != 4
            or scene.player_track_ids is None
            or scene.player_track_ids.tolist()
            != [row["player_track_id"] for row in rows]
        ):
            raise ValueError(
                f"V6 GT rows do not match the reconstructed P axis: {clip}"
            )
        slots = {gid: i for i, gid in enumerate(registry)}
        indices: NDArray[np.int32] = np.full(len(rows), -1, np.int32)
        per_frame: NDArray[np.int32] = np.full(
            (len(rows), scene.num_frames), -1, np.int32
        )
        for i, row in enumerate(rows):
            gid = row["global_player_id"]
            if row["status"] == "accepted" and gid is not None:
                indices[i] = per_frame[i, :] = slots[gid]
            for interval in row["frame_intervals"]:
                per_frame[i, interval["start_frame"] : interval["end_frame"]] = slots[
                    interval["global_player_id"]
                ]
        result = replace(
            scene,
            metadata={
                **scene.metadata,
                "scene_schema_version": 5,
                "player_identities": {
                    "version": 1,
                    "identity_scope": self.document["identity_scope"],
                    "registry_version": self.document["registry_version"],
                    "registry_ids": registry,
                    "source": "annotation",
                    "method": self.document["method"],
                    "margin_kind": "none",
                    "statuses": list(PLAYER_IDENTITY_STATUSES),
                    "links_manifest_sha256": sidecars.links_sha256,
                    "per_player": rows,
                },
            },
            player_global_id_index=indices,
            player_frame_global_id_index=per_frame,
            player_identity_status=np.asarray(
                [PLAYER_IDENTITY_STATUSES.index(row["status"]) for row in rows],
                np.uint8,
            ),
            player_identity_score=np.zeros(len(rows), np.float32),
            player_identity_margin=np.zeros(len(rows), np.float32),
        )
        validate_scene_result_arrays(result)
        sidecars.validate_scene(clip, result)
        return result


@dataclass(frozen=True)
class ReleaseAnnotations:
    truth: GroundTruth
    fields: dict[str, Any]
    sidecars: PlayerIdentitySidecars

    @classmethod
    def write(cls, root: Path, truth: GroundTruth) -> ReleaseAnnotations:
        raw = truth.path.read_bytes()
        if sha256(raw).hexdigest() != truth.sha256:
            raise ValueError("V6 GT changed before copying the reviewed annotation")
        fields, sidecars = write_tracking_annotation_sidecars(
            root,
            truth.path,
            annotation_sha256=truth.sha256,
            visual_review_sha256=truth.visual_review_sha256,
        )
        with (root / TRACKING_ANNOTATION_PATH).open("xb") as stream:
            stream.write(raw)
        fields["tracking_annotation"] = truth.release_reference()
        return cls(truth, fields, sidecars)

    @classmethod
    def from_manifest(cls, root: Path, fields: dict[str, Any]) -> ReleaseAnnotations:
        reference = fields["tracking_annotation"]
        truth = GroundTruth.read(
            regular_file(root, TRACKING_ANNOTATION_PATH),
            reference["sha256"],
            visual_review_sha256=reference["visual_review_sha256"],
        )
        return cls.read(root, truth, fields)

    @classmethod
    def read(
        cls, root: Path, truth: GroundTruth, fields: dict[str, Any]
    ) -> ReleaseAnnotations:
        if (
            fields.get("source") != "annotation"
            or fields.get("annotation_sha256") != truth.sha256
            or fields.get("tracking_annotation") != truth.release_reference()
        ):
            raise ValueError("Release identity references a different GT document")
        FileChecks().check(regular_file(root, TRACKING_ANNOTATION_PATH), truth.sha256)
        registry, links = fields["identity_registry"], fields["player_identity_links"]
        if (
            registry["path"] != REGISTRY_PATH.as_posix()
            or links["path"] != LINKS_PATH.as_posix()
        ):
            raise ValueError("V6 GT sidecars must use the standard release paths")
        sidecars = load_player_identity_sidecars(
            regular_file(root, REGISTRY_PATH),
            regular_file(root, LINKS_PATH),
            registry_sha256=registry["sha256"],
            links_sha256=links["sha256"],
        )
        if (
            sidecars.links["source"] != "annotation"
            or sidecars.links["annotation_sha256"] != truth.sha256
            or sidecars.links["base_manifest_sha256"] != V5_MANIFEST_SHA256
            or set(sidecars.per_clip)
            != {row["clip_id"] for row in truth.document["clips"].values()}
        ):
            raise ValueError("V6 GT sidecars do not match the reviewed annotations")
        return cls(truth, fields, sidecars)

    def promote(self, scene: SceneResult) -> SceneResult:
        return self.truth.promote(scene, self.sidecars)


def validate_match_default(
    sidecars: PlayerIdentitySidecars,
    inputs_path: Path,
    manifest_path: Path,
    manifest_sha256: str,
    truth: GroundTruth,
) -> None:
    inputs = validate_published_auto_links(
        sidecars, inputs_path, manifest_path, manifest_sha256=manifest_sha256
    )
    links: Mapping[str, Any] = sidecars.links
    default = PlayerIdentityLinkingConfig.preset("match_default")
    if links.get("settings") != identity_link_settings(default):
        raise ValueError("Automatic links must use the complete match_default settings")
    if (
        inputs["tracking_sha256"] != truth.document["tracking_sha256"]
        or inputs["visual_review_sha256"] != truth.visual_review_sha256
        or inputs["review_bundle_sha256"] != truth.document["review_bundle_sha256"]
    ):
        raise ValueError(
            "Automatic link inputs use a different reviewed GT tracking inventory"
        )


def publish_auto_sidecars(
    release: Path,
    supplied: Path,
    *,
    manifest_sha256: str,
) -> dict[str, Any]:
    """Adopt precomputed match_default documents beside the release they describe."""
    release, supplied = release.resolve(), supplied.resolve()
    manifest_path = regular_file(release, MANIFEST)
    manifest = read_pinned_json(manifest_path, manifest_sha256)
    if (
        manifest.get("benchmark_id") != "meiji_4cam/multiview-v6"
        or manifest.get("pilot") is not False
    ):
        raise ValueError("Automatic sidecars require a published V6 release")
    rows = {row["clip_id"]: row for row in manifest["clips"]}
    destination = (
        release.with_name("multiview-v6-identity") / manifest_sha256 / "match_default"
    )
    if supplied.is_relative_to(release) or destination.resolve() != destination:
        raise ValueError("Use a sidecar directory separate from the V6 release")
    inputs_file = AUTO_LINK_INPUTS_FILE
    names = (REGISTRY_FILE, LINKS_FILE, GALLERY_FILE, inputs_file)
    docs = {name: regular_file(supplied, name).read_bytes() for name in names}
    hashes = {name: sha256(contents).hexdigest() for name, contents in docs.items()}
    sidecars = load_player_identity_sidecars(
        supplied / REGISTRY_FILE,
        supplied / LINKS_FILE,
        registry_sha256=hashes[REGISTRY_FILE],
        links_sha256=hashes[LINKS_FILE],
    )
    links: Mapping[str, Any] = sidecars.links
    if hashes[inputs_file] != links.get("identity_inputs_sha256"):
        raise ValueError("Automatic links do not pin the supplied input receipt bytes")
    annotations = ReleaseAnnotations.from_manifest(
        release, manifest["player_identities"]
    )
    validate_match_default(
        sidecars,
        supplied / inputs_file,
        manifest_path,
        manifest_sha256,
        annotations.truth,
    )
    if links.get("identity_gallery_sha256") != hashes[GALLERY_FILE] or set(
        sidecars.per_clip
    ) != set(rows):
        raise ValueError(
            "Sidecar links must use match_default on this fixed V6 manifest"
        )
    gallery = load_identity_gallery(
        supplied / GALLERY_FILE,
        hashes[GALLERY_FILE],
        identity_scope=IDENTITY_SCOPE,
        encoder=CLIP_CACHED,
    )
    if (
        tuple(sidecars.registry["registry_ids"]) != gallery.registry_ids
        or sidecars.registry["registry_version"] != gallery.registry_version
        or sidecars.registry["identity_scope"] != gallery.identity_scope
        or links.get("feature_identity") != gallery.feature_identity
    ):
        raise ValueError("Automatic sidecar gallery and registry disagree")
    checks = FileChecks()
    checked_tracking = []
    for clip, row in rows.items():
        track = read_published_tracking(release, row, checks).reference
        checked_tracking.append((clip, track["artifact_id"], track["sha256"]))
        exports = row["exports"]
        archive = regular_file(release, exports["scene/scene"]["path"])
        metadata = regular_file(release, exports["scene/metadata"]["path"])
        if archive.with_suffix(".metadata.json") != metadata:
            raise ValueError(f"V6 scene metadata path changed: {clip}")
        checks.check(archive, exports["scene/scene"]["sha256"])
        checks.check(metadata, exports["scene/metadata"]["sha256"])
        scene = load_scene_result(archive)
        if scene.player_track_ids is None or scene.player_track_ids.tolist() != [
            link["player_track_id"] for link in sidecars.per_clip[clip]
        ]:
            raise ValueError(
                f"Automatic links disagree with the V6 player axis: {clip}"
            )
    annotations.truth.verify_tracking(tracking_pins(checked_tracking))
    binding = {
        "manifest_sha256": manifest_sha256,
        "tracking_sha256": {
            clip: row["tracking"]["sha256"] for clip, row in rows.items()
        },
        "files": hashes,
    }
    if destination.exists():
        if (
            set(path.name for path in destination.iterdir()) != {*names, "binding.json"}
            or json.loads(regular_file(destination, "binding.json").read_bytes())
            != binding
            or any(
                sha256_file(regular_file(destination, name)) != digest
                for name, digest in hashes.items()
            )
        ):
            raise ValueError(
                "Existing automatic sidecars differ from the bound input documents"
            )
        return {"status": "verified", **binding}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".match_default-", dir=destination.parent
    ) as directory:
        staging = Path(directory)
        for name, contents in docs.items():
            (staging / name).write_bytes(contents)
        write_json_atomic(staging / "binding.json", binding)
        os.rename(staging, destination)
    return {"status": "built", **binding}
