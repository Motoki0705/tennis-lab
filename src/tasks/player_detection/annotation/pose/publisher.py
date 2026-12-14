"""Pose manifests publish only completed, identity-checked results or reasoned exclusions."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.base.annotation.artifacts import (
    read_document,
    verify_reference,
    write_document,
)
from src.tasks.base.annotation.contracts import (
    ArtifactRef,
    Document,
    PublicationReceipt,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import load_plan
from src.tasks.base.annotation.publication import publish_directory
from src.tasks.base.annotation.storage.catalog import StorageCatalog
from src.tasks.base.annotation.storage.references import protection

from .approved import validate_result
from .corrected import load_final, open_web, web_clip_digest
from .images import check_timeline


class PosePublicationRequest(Document):
    schema_version: Literal["player.pose-publication.v1"] = "player.pose-publication.v1"
    plan: ArtifactRef
    web_dataset: ArtifactRef
    image_clip_ids: tuple[str, ...]
    results: tuple[ArtifactRef, ...]


class PublishedPose(Document):
    clip_id: str
    image_clip_id: str
    result: ArtifactRef


class PoseSnapshot(Document):
    schema_version: Literal["player.pose-snapshot.v1"] = "player.pose-snapshot.v1"
    request: ArtifactRef
    clips: tuple[PublishedPose, ...]


def _members(images: BallDataset, request: PosePublicationRequest) -> dict[str, str]:
    # The full Web source can also contain clips outside this publication plan.
    ids = request.image_clip_ids
    members = {key.rsplit("__", 1)[-1]: key for key in ids}
    if (
        not ids
        or len(members) != len(ids)
        or set(ids) - {c.clip_id for c in images.clips}
    ):
        raise ValueError("Unknown or duplicate Web clip in pose request")
    return members


def validate_pose_snapshot(layout: AnnotationLayout, snapshot: PoseSnapshot) -> None:
    request = read_document(layout, snapshot.request, PosePublicationRequest)
    # The immutable request identifies the root. Validate the current contents
    # against each pinned clip, not the pre-append hash list of the entire Web root.
    images = open_web(layout, request.web_dataset, pinned_clips=True)
    members = _members(images, request)
    if (
        len(snapshot.clips) != len(members)
        or {c.clip_id: c.image_clip_id for c in snapshot.clips} != members
    ):
        raise ValueError(
            "Pose snapshot must account for every requested Web clip exactly once"
        )
    for published in snapshot.clips:
        result, arrays = validate_result(layout, published.result)
        inputs, _, _ = load_final(layout, result.final_review)
        clip = images.read_clip(published.image_clip_id)
        if (
            published.clip_id != result.identity.clip_id
            or result.identity.image != clip.shard_sha256
            or inputs.input.clip_sha256 != web_clip_digest(images, clip)
        ):
            raise ValueError("Pose publication changed clip, image or frame identity")
        images.verify_shard(published.image_clip_id)
        if arrays is not None:
            check_timeline(arrays, clip)


class PosePublisher:
    def __init__(self, layout: AnnotationLayout) -> None:
        if layout.review_namespace is not None:
            raise ValueError("Benchmark reviews cannot publish poses")
        self.layout = layout

    def publish(self, request: PosePublicationRequest) -> ArtifactRef:
        layout = self.layout
        plan = load_plan(verify_reference(layout, request.plan))
        task = next((t for t in plan.tasks if t.task == "player"), None)
        product = (
            next((p for p in task.products if p.product == "pose"), None)
            if task
            else None
        )
        if (
            plan.phase != "production"
            or plan.annotation_root != str(layout.root)
            or product is None
            or (product.dataset_task, product.component)
            != ("player_detection", "player_pose")
        ):
            raise ValueError(
                "Pose publication requires the planned player_detection/player_pose product"
            )
        intent_path = layout.path(
            "campaigns", "pose-publications", request.sha256, "intent.json"
        )
        # write_document below requires a byte-identical intent on recovery.
        images = open_web(
            layout, request.web_dataset, pinned_clips=intent_path.is_file()
        )
        members = _members(images, request)
        results: dict[str, ArtifactRef] = {}
        base = (
            read_document(layout, product.base_snapshot, PoseSnapshot)
            if product.base_snapshot
            else None
        )
        if base:
            validate_pose_snapshot(layout, base)
            results.update({c.clip_id: c.result for c in base.clips})
        added = []
        # The snapshot retains each result and pinned input retains its shard.
        # Keep the immutable intent and plan, never the mutable Web hash list.
        documents: list[Document] = [request.plan]
        adoptions = []
        for reference in request.results:
            result, _ = validate_result(layout, reference)
            inputs, final, _ = load_final(layout, result.final_review)
            if (
                inputs.context.plan != request.plan
                or result.identity.clip_id in results
                or result.policy != product.generation_policy
            ):
                raise ValueError(
                    "Pose addition duplicates a clip or belongs to another plan"
                )
            results[result.identity.clip_id] = reference
            added.append(result.identity.clip_id)
            adoptions.append(inputs.binding.bbox_review)
            documents.extend((result, final, inputs.input))
        if results.keys() != members.keys():
            raise ValueError("Pending/unreviewed/ungenerated poses cannot be published")
        intent = write_document(layout, intent_path, request)
        expected = PoseSnapshot(
            request=intent,
            clips=tuple(
                PublishedPose(
                    clip_id=key,
                    image_clip_id=image_id,
                    result=results[key],
                )
                for key, image_id in members.items()
            ),
        )
        validate_pose_snapshot(layout, expected)
        relative = f"player_detection/{product.dataset_version}/player_pose"

        def build(_staging: Path, _destination: Path) -> PoseSnapshot:
            return expected

        def validate(snapshot: PoseSnapshot, _staging: Path | None) -> None:
            if snapshot != expected:
                raise ValueError("Pose snapshot differs from its publication intent")
            validate_pose_snapshot(layout, snapshot)

        snapshot_ref, snapshot = publish_directory(
            layout, relative, intent, kind=PoseSnapshot, build=build, validate=validate
        )
        receipt = PublicationReceipt(
            task="player",
            product="pose",
            request_id=request.sha256,
            base_snapshot=product.base_snapshot,
            snapshot=snapshot_ref,
            adoptions=tuple(adoptions),
            added_clips=tuple(added),
            reused_clips=tuple(c.clip_id for c in base.clips) if base else (),
        )
        reference = write_document(
            layout,
            layout.path(
                "campaigns", "pose-publications", request.sha256, "receipt.json"
            ),
            receipt,
        )
        StorageCatalog(layout).protect(
            protection(
                layout,
                identity="publication-v1-" + reference.digest,
                kind="publication",
                reason="approved poses, ID decisions and matching ball images",
                roots=(reference, intent),
                documents=(
                    receipt,
                    snapshot,
                    *documents,
                    *((base,) if base else ()),
                ),
            )
        )
        return reference


def validate_pose_receipt(
    layout: AnnotationLayout, receipt_ref: ArtifactRef
) -> PoseSnapshot:
    """Validate the annotation plan and its result references before using them."""
    receipt = read_document(layout, receipt_ref, PublicationReceipt)
    if (receipt.task, receipt.product) != ("player", "pose"):
        raise ValueError("Pose publication requires a player/pose publication receipt")
    snapshot: PoseSnapshot = read_document(layout, receipt.snapshot, PoseSnapshot)
    request = read_document(layout, snapshot.request, PosePublicationRequest)
    if receipt.request_id != request.sha256:
        raise ValueError("Pose publication receipt and snapshot differ")
    validate_pose_snapshot(layout, snapshot)
    plan = load_plan(verify_reference(layout, request.plan))
    task = next(t for t in plan.tasks if t.task == "player")
    product = next(p for p in task.products if p.product == "pose")
    if (
        plan.phase != "production"
        or plan.annotation_root != str(layout.root)
        or (product.dataset_task, product.component)
        != ("player_detection", "player_pose")
        or receipt.snapshot.path
        != f"player_detection/{product.dataset_version}/player_pose/snapshot.json"
    ):
        raise ValueError("Pose publication receipt differs from its planned location")
    base = (
        read_document(layout, product.base_snapshot, PoseSnapshot)
        if product.base_snapshot
        else None
    )
    if base is not None:
        validate_pose_snapshot(layout, base)
    results = {c.clip_id: c.result for c in base.clips} if base else {}
    added, adoptions = [], []
    for reference in request.results:
        result, _ = validate_result(layout, reference)
        inputs, _, _ = load_final(layout, result.final_review)
        if (
            result.identity.clip_id in results
            or inputs.context.plan != request.plan
            or result.policy != product.generation_policy
        ):
            raise ValueError("Pose publication receipt has a different result/plan")
        results[result.identity.clip_id] = reference
        added.append(result.identity.clip_id)
        adoptions.append(inputs.binding.bbox_review)
    if (
        receipt.base_snapshot,
        receipt.added_clips,
        receipt.reused_clips,
        receipt.adoptions,
    ) != (
        product.base_snapshot,
        tuple(added),
        tuple(c.clip_id for c in base.clips) if base else (),
        tuple(adoptions),
    ) or results != {c.clip_id: c.result for c in snapshot.clips}:
        raise ValueError("Pose publication receipt membership differs from snapshot")
    return snapshot
