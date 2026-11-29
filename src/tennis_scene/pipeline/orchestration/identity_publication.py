"""Adopt the video linking result after every clip's export validates."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.tennis_scene.pipeline.components.people.player_identity_features import (
    IDENTITY_FEATURES_NODE,
)
from src.tennis_scene.pipeline.orchestration.clip_inputs import PreparedDatasetClip
from src.tennis_scene.pipeline.orchestration.dataset_publication import (
    _failure_path,
    annotation_document,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ClipStore, clip_store_lock
from src.tennis_scene.pipeline.storage.scene_export import write_scene_export
from src.tennis_scene.pipeline.storage.scene_pointers import (
    read_pending_scene_update,
    replace_scene_pointers,
    require_stable_scene_pointers,
)
from src.tennis_scene.player_identity.export import (
    GALLERY_FILE,
    LINKS_FILE,
    REGISTRY_FILE,
    promote_scene,
    write_identity_outputs,
)
from src.tennis_scene.player_identity.linking import LinkingResult
from src.tennis_scene.player_identity.linking_config import PlayerIdentityLinkingConfig
from src.tennis_scene.player_identity.sidecars import PlayerIdentitySidecars
from src.utils.checksum import dual_sha256
from src.utils.io import json_value, write_json_atomic

_UPDATES = Path("updates") / "player_identity"
_RECOVERY = "rerun run_video_batch with player_identity_linking.enabled=true to recover the saved scene pointers."


@dataclass(frozen=True)
class _Pointers:
    scene: str
    annotation: str | None

    @classmethod
    def read(cls, root: Path) -> _Pointers:
        annotation = root / "annotation.json"
        return cls(
            (root / "scene.json").read_bytes().decode("utf-8"),
            annotation.read_bytes().decode("utf-8") if annotation.is_file() else None,
        )


@dataclass(frozen=True)
class _Adoption:
    root: Path
    before: _Pointers
    after: _Pointers

    @property
    def receipt(self) -> Path:
        return self.root / _UPDATES / f"{document_digest((self.before, self.after))}.json"

    @property
    def archive(self) -> Path:
        relative: str = json.loads(self.after.scene)["exports"]["scene"]["files"]["scene"]["path"]
        return self.root / relative

    def apply(self, *, restore: bool = False) -> None:
        current = _Pointers.read(self.root)
        if current.scene not in (self.before.scene, self.after.scene) or current.annotation not in (
            self.before.annotation, self.after.annotation,
        ):
            raise ValueError(f"Clip publication pointers changed independently: {self.root}")
        desired = self.before if restore else self.after
        if desired == current and read_pending_scene_update(self.root) is None:
            return
        record = {"before": self.before, "after": self.after}
        if self.receipt.exists():
            if json.loads(self.receipt.read_text()) != json_value(record):
                raise ValueError(f"Identity publication receipt changed: {self.receipt}")
        else:
            write_json_atomic(self.receipt, record)
        replace_scene_pointers(self.root, scene=desired.scene, annotation=desired.annotation,
                               receipt=self.receipt, recovery=_RECOVERY)


def recover_linked_pointers(root: Path) -> None:
    """Restore an interrupted pair before opening its store for another batch."""
    with clip_store_lock(root):
        pending = read_pending_scene_update(root)
        if pending is None:
            return
        if pending.receipt.parent != root.resolve() / _UPDATES or not pending.receipt.is_file():
            raise pending.error()
        record = json.loads(pending.receipt.read_text())
        update = _Adoption(root.resolve(), _Pointers(**record["before"]), _Pointers(**record["after"]))
        if update.receipt != pending.receipt:
            raise ValueError(f"Identity publication receipt hash differs: {pending.receipt}")
        update.apply(restore=True)


def _stage_clip(
    executor: PlanExecutor, clip: PreparedDatasetClip, store: ClipStore, identity: Mapping[str, object],
    pipeline_yaml: str, sidecars: PlayerIdentitySidecars, linking: LinkingResult,
) -> _Adoption:
    plan = executor.plan
    clip_id = clip.inputs.record.clip_id
    root = store.root
    require_stable_scene_pointers(root)
    before = _Pointers.read(root)
    index = json.loads(before.scene)
    scene_key = plan.scene_key(clip_id)
    features_key = (clip_id, IDENTITY_FEATURES_NODE)
    references = {key[1]: plan.references[key] for key in (scene_key, features_key)}
    if any(index["artifacts"].get(node) != json_value(ref) for node, ref in references.items()):
        raise ValueError(f"{clip_id}: cannot publish links over superseded component inputs")
    scene = promote_scene(executor.output(scene_key), sidecars, linking.links[clip_id])
    export_id = document_digest({"inputs": references, "links_manifest_sha256": sidecars.links_sha256})
    destination = root / "exports" / export_id
    scene_path = destination / "scene.npz"
    if not destination.exists():
        write_scene_export(scene, destination)
    export = {"inputs": json_value(references), "files": {
        role: {"path": path.relative_to(root).as_posix(), "sha256": dual_sha256(path)}
        for role, path in (("scene", scene_path), ("metadata", scene_path.with_suffix(".metadata.json")))
    }}
    active = index["exports"].get("scene")
    if active is not None and active["inputs"] == export["inputs"] and (
        active["files"]["scene"]["path"] == export["files"]["scene"]["path"] and active != export
    ):
        raise ValueError(f"{clip_id}: the adopted linked export changed on disk")
    index["exports"]["scene"] = export
    marker = annotation_document(
        clip.inputs, scene, pipeline_config_yaml=pipeline_yaml,
        publication_identity=identity, expected_scene=scene_path, index=index,
    )
    marker["player_identity_links_sha256"] = sidecars.links_sha256
    old_marker = {} if before.annotation is None else json.loads(before.annotation)
    if active == export and {**old_marker, "generated_at": marker["generated_at"]} == marker:
        return _Adoption(root, before, before)
    index["revision"] += 1
    return _Adoption(root, before, _Pointers(
        json.dumps(index, ensure_ascii=False, sort_keys=True),
        json.dumps(marker, ensure_ascii=False, sort_keys=True),
    ))


def publish_linked_video(
    directory: Path, executor: PlanExecutor, clips: Mapping[str, PreparedDatasetClip], linking: LinkingResult,
    config: PlayerIdentityLinkingConfig, *, identity: Mapping[str, object], pipeline_yaml: str,
) -> dict[str, Any]:
    """Publish a content-pinned sidecar generation and each validated clip."""
    directory.mkdir(parents=True, exist_ok=True)
    plan = executor.plan
    base_digest = document_digest([
        (clip_id, clips[clip_id].inputs.manifest_sha256, plan.references[(clip_id, IDENTITY_FEATURES_NODE)])
        for clip_id in linking.links
    ])
    with clip_store_lock(directory), TemporaryDirectory(prefix=".staging-", dir=directory) as temporary, ExitStack() as locks:
        staged = Path(temporary) / "outputs"
        hashes = write_identity_outputs(staged, linking, config, base_manifest_sha256=base_digest)
        sidecars = hashes.open(staged)
        destination = directory / hashes.links_sha256
        for clip_id in sorted(clips):
            locks.enter_context(clip_store_lock(plan.clips[clip_id].store.root))
        changes = {
            clip_id: _stage_clip(executor, clip, plan.clips[clip_id].store, identity, pipeline_yaml, sidecars, linking)
            for clip_id, clip in clips.items()
        }
        if destination.exists():
            hashes.open(destination)
            if dual_sha256(destination / GALLERY_FILE) != hashes.gallery_sha256:
                raise ValueError(f"Existing identity gallery changed on disk: {destination}")
        else:
            staged.replace(destination)

        attempted: list[_Adoption] = []
        try:
            for clip_id, update in changes.items():
                clips[clip_id].inputs.snapshot.assert_unchanged()
                attempted.append(update)
                update.apply()
        except BaseException:
            for update in reversed(attempted):
                update.apply(restore=True)
            raise
        for clip in clips.values():
            _failure_path(clip.inputs.clip_dir, identity).unlink(missing_ok=True)

    plan.exports.update({clip_id: update.archive for clip_id, update in changes.items()})
    return {
        "status": "complete", "identity_scope": linking.gallery.identity_scope,
        "anchor_clip_id": linking.anchor_clip_id, "gallery_updates": len(linking.updates),
        "player_identity_links": {"path": str(destination / LINKS_FILE), "sha256": hashes.links_sha256},
        "identity_registry": {"path": str(destination / REGISTRY_FILE), "sha256": hashes.registry_sha256},
        "identity_gallery": {"path": str(destination / GALLERY_FILE), "sha256": hashes.gallery_sha256},
        "clips": {
            clip_id: {
                "status": "reused" if update.before == update.after else "published",
                "annotation_path": str(update.root / "annotation.json"),
                "scene_archive": str(update.archive),
                "link_statuses": dict(Counter(item.status for item in linking.links[clip_id])),
            }
            for clip_id, update in changes.items()
        },
    }
