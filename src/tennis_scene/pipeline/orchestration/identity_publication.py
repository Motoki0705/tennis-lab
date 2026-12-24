"""Stage and recover whole-video changes to the published scene pointers."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol, TypeVar

from src.tennis_scene.pipeline.components.events.event_detection import (
    EVENT_DETECTION,
    EventDetectionResult,
)
from src.tennis_scene.pipeline.components.people.player_identity_features import (
    IDENTITY_FEATURES_NODE,
)
from src.tennis_scene.pipeline.orchestration.clip_inputs import PreparedDatasetClip
from src.tennis_scene.pipeline.orchestration.dataset_publication import (
    annotation_document,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import (
    ArtifactRef,
    ClipStore,
    clip_store_lock,
)
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import write_scene_export
from src.tennis_scene.pipeline.storage.scene_pointers import (
    begin_scene_pointer_update,
    finish_scene_pointer_update,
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
    write_pipeline_identity_outputs,
)
from src.tennis_scene.player_identity.linking import LinkingResult, PlayerLink
from src.tennis_scene.player_identity.linking_config import PlayerIdentityLinkingConfig
from src.tennis_scene.player_identity.sidecars import PlayerIdentitySidecars
from src.tennis_scene.schema import SceneResult
from src.utils.checksum import dual_sha256
from src.utils.io import json_value, write_json_atomic

_UPDATES = Path("updates") / "player_identity"
_JOURNAL = ".video-scene-update.json"
_JOURNAL_SCHEMA = "tennis_scene_video_pointer_update_v1"
_RECOVERY = "rerun run_video_batch for the full video to recover the saved scene pointers."

ResultT = TypeVar("ResultT")


class ForEachClip(Protocol):
    """Call a function with the arguments of every clip, possibly in other processes."""

    def __call__(
        self, function: Callable[..., ResultT], inputs: Mapping[str, tuple[Any, ...]]
    ) -> Mapping[str, ResultT]: ...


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
    def export(self) -> dict[Path, str]:
        """The archive and its metadata, with the checksums that the new index records."""
        files = json.loads(self.after.scene)["exports"]["scene"]["files"]
        return {self.root / files[role]["path"]: files[role]["sha256"] for role in ("scene", "metadata")}

    @property
    def archive(self) -> Path:
        return next(iter(self.export))

    def verify_owner(self) -> None:
        current = _Pointers.read(self.root)
        if current.scene not in (self.before.scene, self.after.scene) or current.annotation not in (
            self.before.annotation, self.after.annotation,
        ):
            raise ValueError(f"Clip publication pointers changed independently: {self.root}")
        pending = read_pending_scene_update(self.root)
        if pending is not None and pending.receipt != self.receipt:
            raise pending.error()

    def save(self) -> None:
        record = {"before": self.before, "after": self.after}
        if self.receipt.exists():
            if json.loads(self.receipt.read_text()) != json_value(record):
                raise ValueError(f"Identity publication receipt changed: {self.receipt}")
        else:
            write_json_atomic(self.receipt, record)

    def apply(self, *, restore: bool) -> None:
        desired = self.before if restore else self.after
        replace_scene_pointers(self.root, scene=desired.scene, annotation=desired.annotation,
                               receipt=self.receipt, recovery=_RECOVERY, keep_pending=True)


def _guard_all(updates: Mapping[str, _Adoption]) -> None:
    for update in updates.values():
        update.verify_owner()
    for update in updates.values():
        begin_scene_pointer_update(update.root, receipt=update.receipt, recovery=_RECOVERY)


def _finish_all(journal: Path, updates: Mapping[str, _Adoption]) -> None:
    for update in updates.values():
        finish_scene_pointer_update(update.root, receipt=update.receipt)
    journal.unlink()


def _recover_locked(journal: Path, roots: Mapping[str, Path]) -> None:
    state = json.loads(journal.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise ValueError(f"Invalid video scene publication journal: {journal}")
    phase = state.get("phase")
    receipts = state.get("receipts")
    if (state.get("schema") != _JOURNAL_SCHEMA or phase not in ("prepared", "committed")
            or not isinstance(receipts, dict) or not receipts):
        raise ValueError(f"Invalid video scene publication journal: {journal}")
    if receipts.keys() - roots.keys():
        raise ValueError(f"Pending scene publication requires the full video: {journal}. {_RECOVERY}")
    updates = {}
    for clip_id, relative in receipts.items():
        root = roots[clip_id].resolve()
        if not isinstance(relative, str) or Path(relative).is_absolute():
            raise ValueError(f"Invalid video scene publication receipt path for {clip_id}: {journal}")
        receipt = (root / relative).resolve()
        if receipt.parent != root / _UPDATES or not receipt.is_file():
            raise ValueError(f"Missing or invalid video scene publication receipt: {receipt}")
        record = json.loads(receipt.read_text(encoding="utf-8"))
        update = _Adoption(root, _Pointers(**record["before"]), _Pointers(**record["after"]))
        if update.receipt != receipt:
            raise ValueError(f"Identity publication receipt hash differs: {receipt}")
        updates[clip_id] = update
    _guard_all(updates)
    for update in updates.values():
        update.apply(restore=phase == "prepared")
    _finish_all(journal, updates)


@contextmanager
def _locked_clips(roots: Mapping[str, Path]) -> Iterator[None]:
    with ExitStack() as locks:
        for clip_id in sorted(roots):
            locks.enter_context(clip_store_lock(roots[clip_id]))
        yield


def recover_video_publication(directory: Path, roots: Mapping[str, Path]) -> None:
    """Recover an interrupted video switch before allowing either batch mode to use it."""
    if not directory.is_dir():
        return
    with clip_store_lock(directory):
        journal = directory / _JOURNAL
        if not journal.exists():
            return
        with _locked_clips(roots):
            _recover_locked(journal, roots)


def _switch_video(directory: Path, changes: Mapping[str, _Adoption]) -> None:
    journal = directory / _JOURNAL
    if journal.exists():
        raise ValueError(f"Another scene publication is pending: {journal}. {_RECOVERY}")
    updates = {clip_id: update for clip_id, update in changes.items() if update.before != update.after}
    if not updates:
        return
    for update in updates.values():
        update.save()
    state = {"schema": _JOURNAL_SCHEMA, "phase": "prepared", "receipts": {
        clip_id: update.receipt.relative_to(update.root).as_posix() for clip_id, update in updates.items()
    }}
    write_json_atomic(journal, state)
    try:
        _guard_all(updates)
        for update in updates.values():
            update.apply(restore=False)
        write_json_atomic(journal, {**state, "phase": "committed"})
    except BaseException:
        _recover_locked(journal, {clip_id: update.root for clip_id, update in updates.items()})
        raise
    _finish_all(journal, updates)


def _adoption(
    store: ClipStore, before: _Pointers, index: dict[str, Any], marker: dict[str, Any],
) -> _Adoption:
    old_marker = {} if before.annotation is None else json.loads(before.annotation)
    if json.loads(before.scene) == index and {**old_marker, "generated_at": marker["generated_at"]} == marker:
        return _Adoption(store.root, before, before)
    index["revision"] += 1
    return _Adoption(store.root, before, _Pointers(
        json.dumps(index, ensure_ascii=False, sort_keys=True),
        json.dumps(marker, ensure_ascii=False, sort_keys=True),
    ))


def _stage_clip(
    executor: PlanExecutor, clip: PreparedDatasetClip, store: ClipStore, identity: Mapping[str, object],
    pipeline_yaml: str, sidecars: PlayerIdentitySidecars, linking: LinkingResult,
) -> _Adoption:
    plan = executor.plan
    clip_id = clip.inputs.record.clip_id
    scene_key = plan.scene_key(clip_id)
    features_key = (clip_id, IDENTITY_FEATURES_NODE)
    return _stage_linked_scene(
        clip, store, executor.output(scene_key),
        {key[1]: plan.references[key] for key in (scene_key, features_key)},
        sidecars, linking.links[clip_id], identity=identity, pipeline_yaml=pipeline_yaml,
    )


def _stage_linked_scene(
    clip: PreparedDatasetClip, store: ClipStore, base: SceneResult,
    references: Mapping[str, ArtifactRef], sidecars: PlayerIdentitySidecars,
    links: tuple[PlayerLink, ...], *, identity: Mapping[str, object], pipeline_yaml: str,
) -> _Adoption:
    clip_id = clip.inputs.record.clip_id
    root = store.root
    require_stable_scene_pointers(root)
    before = _Pointers.read(root)
    index = store.staged_index_for_publication(before.scene)
    if any(index["artifacts"].get(node) != json_value(ref) for node, ref in references.items()):
        raise ValueError(f"{clip_id}: cannot publish links over superseded component inputs")
    scene = promote_scene(base, sidecars, links)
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
    return _adoption(store, before, index, marker)


def _stage_tracked_clip(
    clip: PreparedDatasetClip, store: ClipStore, sidecars: PlayerIdentitySidecars,
    links: tuple[PlayerLink, ...], tracking_sha256: str, identity: Mapping[str, object], pipeline_yaml: str,
) -> _Adoption:
    """Prepare one clip. The process that publishes the video holds the lock of its store."""
    references = store.references()
    if references["multiview_tracking"].sha256 != tracking_sha256:
        raise ValueError(f"{clip.inputs.record.clip_id}: selected tracks changed before identity publication")
    annotation = references[EVENT_DETECTION]
    change = _stage_linked_scene(
        clip, store, store.load(annotation, ArtifactCodec(EventDetectionResult)), {EVENT_DETECTION: annotation},
        sidecars, links, identity=identity, pipeline_yaml=pipeline_yaml,
    )
    clip.inputs.snapshot.assert_unchanged()
    return change


def publish_tracked_video(
    directory: Path, clips: Sequence[PreparedDatasetClip], linking: LinkingResult,
    config: PlayerIdentityLinkingConfig, *, tracking: Mapping[str, str], evidence: Mapping[str, Any],
    code: str, pipeline_yaml: str, for_each_clip: ForEachClip,
) -> tuple[tuple[Path, ...], dict[Path, str]]:
    """Adopt links for the tracked scene using its validated annotation component.

    Return the published files and the checksums of those that were hashed on the way.
    """
    roots = {clip.inputs.record.clip_id: clip.inputs.scene_dir for clip in clips}
    if roots.keys() != linking.links.keys() or roots.keys() != tracking.keys() or roots.keys() != evidence.keys():
        raise ValueError("Identity linking must cover all published match clips")
    stores = {
        clip.inputs.record.clip_id: ClipStore(
            clip.inputs.scene_dir, json_value(clip.media.source), memory_entries=0, defer_adoption=True
        )
        for clip in clips
    }
    directory.mkdir(parents=True, exist_ok=True)
    with (clip_store_lock(directory), TemporaryDirectory(prefix=".staging-", dir=directory) as temporary,
          _locked_clips(roots)):
        staged = Path(temporary)
        hashes = write_identity_outputs(
            staged, linking, config,
            base_manifest_sha256=document_digest({
                clip.inputs.record.clip_id: clip.inputs.manifest_sha256 for clip in clips
            }),
            tracking_sha256=document_digest(tracking), identity_inputs_sha256=document_digest(evidence),
        )
        sidecars = hashes.open(staged)
        destination = directory / hashes.links_sha256
        identity = {"code": code, "links": hashes.links_sha256}
        changes = for_each_clip(_stage_tracked_clip, {
            key: (clip, stores[key], sidecars, linking.links[key], tracking[key], identity, pipeline_yaml)
            for clip in clips for key in (clip.inputs.record.clip_id,)
        })
        if destination.is_dir():
            hashes.open(destination)
            if dual_sha256(destination / GALLERY_FILE) != hashes.gallery_sha256:
                raise ValueError("Existing identity gallery changed on disk")
        else:
            staged.rename(destination)
        _switch_video(directory, changes)
    exports = {path: digest for change in changes.values() for path, digest in change.export.items()}
    pointers = (change.root / name for change in changes.values() for name in ("scene.json", "annotation.json"))
    sidecar_files = (destination / name for name in (REGISTRY_FILE, LINKS_FILE, GALLERY_FILE))
    return (*sidecar_files, *pointers, *exports), exports


def publish_linked_video(
    directory: Path, executor: PlanExecutor, clips: Mapping[str, PreparedDatasetClip], linking: LinkingResult,
    config: PlayerIdentityLinkingConfig, *, identity: Mapping[str, object], pipeline_yaml: str,
) -> dict[str, Any]:
    """Publish a content-pinned sidecar generation and each validated clip."""
    directory.mkdir(parents=True, exist_ok=True)
    plan = executor.plan
    inputs = {
        clip_id: (clips[clip_id].inputs.manifest_sha256, plan.references[(clip_id, IDENTITY_FEATURES_NODE)])
        for clip_id in linking.links
    }
    roots = {clip_id: plan.clips[clip_id].store.root for clip_id in clips}
    with (clip_store_lock(directory), TemporaryDirectory(prefix=".staging-", dir=directory) as temporary,
          _locked_clips(roots)):
        staged = Path(temporary) / "outputs"
        hashes = write_pipeline_identity_outputs(staged, linking, config, inputs=inputs)
        sidecars = hashes.open(staged)
        destination = directory / hashes.links_sha256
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

        for clip in clips.values():
            clip.inputs.snapshot.assert_unchanged()
        _switch_video(directory, changes)
        for clip in clips.values():
            (clip.inputs.scene_dir / "failure.json").unlink(missing_ok=True)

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


def publish_unlinked_video(
    directory: Path, executor: PlanExecutor, clips: Mapping[str, PreparedDatasetClip],
    scenes: Mapping[str, tuple[SceneResult, Path]], *, identity: Mapping[str, object], pipeline_yaml: str,
) -> dict[str, Path]:
    """Switch a previously linked video to its reconstruction exports."""
    stores = {clip_id: executor.plan.clips[clip_id].store for clip_id in clips}
    with clip_store_lock(directory), _locked_clips({key: store.root for key, store in stores.items()}):
        changes = {}
        for clip_id, clip in clips.items():
            store = stores[clip_id]
            require_stable_scene_pointers(store.root)
            before = _Pointers.read(store.root)
            index = store.staged_index_for_publication(before.scene)
            scene, archive = scenes[clip_id]
            marker = annotation_document(clip.inputs, scene, pipeline_config_yaml=pipeline_yaml,
                                         publication_identity=identity, expected_scene=archive, index=index)
            changes[clip_id] = _adoption(store, before, index, marker)
        for clip in clips.values():
            clip.inputs.snapshot.assert_unchanged()
        _switch_video(directory, changes)
        for clip in clips.values():
            (clip.inputs.scene_dir / "failure.json").unlink(missing_ok=True)
    return {clip_id: update.root / "annotation.json" for clip_id, update in changes.items()}
