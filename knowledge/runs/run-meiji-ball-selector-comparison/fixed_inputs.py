"""Load verified inputs and build the camera-local replay bundle for one split."""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from omegaconf import OmegaConf

from src.tennis_scene.ball_events.observations import PlayerEvidence
from src.tennis_scene.evaluation.ball3d.bundle import _lineage, _load_component
from src.tennis_scene.evaluation.ball3d.loco import (
    BallCandidatePool,
    EvidenceManifest,
    FixedCourtGeometry,
    ModelBallView,
    ModelEvidence,
    SelectedBall2D,
)
from src.tennis_scene.evaluation.ball3d.loco_geometry import (
    COURT_PLAYER_STAGES,
    load_geometry_inventory,
)
from src.tennis_scene.evaluation.ball3d.loco_reference import (
    Ball2DReference,
    EventReference,
    load_audit_reference,
    load_meiji_benchmark,
)
from src.tennis_scene.evaluation.ball3d.storage import (
    checked_path,
    load_typed,
    read_json,
    save_typed,
)
from src.tennis_scene.ground_truth import ReferenceIdentity
from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionOutput
from src.tennis_scene.pipeline.components.ball.ball_points import (
    BallPointsInput,
    BallPointsModule,
    BallPointsV4,
)
from src.tennis_scene.pipeline.components.ball.selection.candidates import (
    BallCandidateDecoder,
)
from src.tennis_scene.pipeline.components.ball.selection.contracts import (
    BallCandidateSet,
)
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.people.triangulation import (
    PlayerTriangulationOutput,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.utils.checksum import dual_sha256
from src.utils.geometry.temporal_smoothing import TemporalSmoothingConfig
from src.utils.io import write_json_atomic
from src.utils.schema.player import COCO_KP_IDX
from src.utils.video.reader import read_video_timestamps

BUNDLE = Path(__file__).resolve().parent
ROOT = BUNDLE.parents[2]
EVIDENCE_RECORDS = BUNDLE.parent / "run-i2741-meiji-ball-evidence"
PIPELINE = ROOT / "src/tennis_scene/configs/pipeline.yaml"
PLAYER_RECORD = BUNDLE.parent / "run-i2363-trt-player-video/clips.csv"
VIEW_SCHEMA = "meiji4_ball_selector_replay_view.v1"
PLAYER_SCHEMA = "meiji4_ball_selector_players.v1"


@dataclass(frozen=True)
class Trace:
    selected: SelectedBall2D
    rank: NDArray[np.int64]
    reason: NDArray[np.uint8]
    track_start: NDArray[np.bool_] | None
    search: dict[str, int]


@dataclass(frozen=True)
class ReplayView:
    model: ModelBallView
    candidates: BallCandidateSet
    current: Trace
    current_cpu_s: float
    current_wall_s: float


@dataclass(frozen=True)
class PinnedPlayers:
    evidence: PlayerEvidence | None
    receipt: dict[str, Any]


def verify_file(path: Path, expected: str) -> None:
    if dual_sha256(path) != expected:
        raise ValueError(f"Pinned SHA-256 differs: {path}")


def pinned_json(path: Path, expected: str) -> dict[str, Any]:
    verify_file(path, expected)
    document: dict[str, Any] = read_json(path)
    return document


class FixedInputs:
    def __init__(self, evidence_root: Path, geometry_root: Path, archive: Path) -> None:
        self.plan = read_json(BUNDLE / "plan.json")
        self.evidence_root, self.archive = evidence_root.resolve(), archive.resolve()
        self.inventory = load_geometry_inventory(
            geometry_root, expected_sha256=self.plan["geometry_sha256"]
        )
        self.evidence = pinned_json(
            self.evidence_root / "verified-evidence/evidence-manifest.json",
            self.plan["evidence_sha256"],
        )
        self.audit = pinned_json(
            EVIDENCE_RECORDS / "input-manifest.json", self.plan["input_manifest_sha256"]
        )
        self.audit_dir = EVIDENCE_RECORDS / "audit-reference"
        self.audit_labels = pinned_json(
            self.audit_dir / "audit-reference-manifest.json",
            self.plan["audit_manifest_sha256"],
        )
        model = self.evidence["config"]
        detector = model["ball_detection"]
        if (
            self.evidence["clip_count"] != 69
            or self.evidence["camera_count"] != 4
            or self.evidence["input_manifest_sha256"]
            != self.plan["input_manifest_sha256"]
            or self.audit_labels["input_manifest_sha256"]
            != self.plan["input_manifest_sha256"]
            or self.plan["checkpoint_sha256"] != model["checkpoint"]["sha256"]
            or self.plan["score_threshold"] != detector["score_threshold"]
            or self.plan["subpixel_refine"] != detector["subpixel_refine"]
        ):
            raise ValueError(
                "The geometry, audits, and fixed detector config must belong to the declared replay"
            )
        benchmark = self.audit["benchmarks"]["multiview-v5"]
        if (
            not benchmark["sha256"]
            == self.plan["benchmark_sha256"]
            == self.inventory.benchmark_sha256
        ):
            raise ValueError("Geometry and scoring splits must use the same benchmark")
        self.benchmark = load_meiji_benchmark(
            Path(benchmark["path"]), expected_sha256=benchmark["sha256"]
        )
        splits = self.benchmark.splits
        if (
            splits != {c: entry.split for c, entry in self.inventory.clips.items()}
            or splits != {c: row["split"] for c, row in self.audit["clips"].items()}
            or splits != {c: row["split"] for c, row in self.evidence["clips"].items()}
        ):
            raise ValueError(
                "The detector, benchmark, and court geometry splits differ"
            )
        verify_file(PIPELINE, self.plan["pipeline_sha256"])
        config = OmegaConf.to_container(OmegaConf.load(PIPELINE), resolve=False)
        if (
            not isinstance(config, dict)
            or config["ball_smoothing"] != model["ball_smoothing"]
        ):
            raise ValueError(
                "The current pipeline must retain the replay's LOESS settings"
            )
        self.smoothing = TemporalSmoothingConfig(**model["ball_smoothing"])
        self.defaults: dict[str, Any] = config["ball_points"]
        self.decoder = BallCandidateDecoder(
            self.plan["score_threshold"], self.plan["subpixel_refine"]
        )
        with PLAYER_RECORD.open(newline="") as rows:
            self.player_status = {
                row["clip_id"]: row["status"] for row in csv.DictReader(rows)
            }
        if set(self.player_status) != splits.keys():
            raise ValueError(
                "The source player run must account for the same fixed clips"
            )

    def members(self, split: str) -> list[str]:
        if split not in ("val", "test"):
            raise ValueError("This experiment only scores the val and test splits")
        clips = [
            clip
            for clip, entry in sorted(self.inventory.clips.items())
            if entry.split == split
        ]
        if len(clips) != 11 or any(
            self.inventory.clips[clip].geometry is None for clip in clips
        ):
            raise ValueError(
                "The fixed experiment expects 11 geometry-qualified clips per split"
            )
        return clips

    def geometry(self, clip: str) -> FixedCourtGeometry:
        geometry = self.inventory.clips[clip].geometry
        if geometry is None:
            raise ValueError(f"Missing fixed geometry: {clip}")
        return geometry

    def media(self, identity: ReferenceIdentity, camera: str) -> Path:
        row = self.audit["clips"][identity.clip_id]["media"][camera]
        if row["sha256"] != identity.video_sha256[camera]:
            raise ValueError("Media identity disagrees with the fixed geometry")
        return Path(row["path"])

    def references(
        self, identity: ReferenceIdentity
    ) -> tuple[dict[str, Ball2DReference], EventReference]:
        clip = identity.clip_id
        external = self.audit["clips"][clip]["external_2d_reference"]
        visual = self.audit_labels["references"][clip]
        return {
            "external": self.benchmark.load_external(
                Path(external["path"]), identity, expected_sha256=external["sha256"]
            ),
            "audit": load_audit_reference(
                checked_path(self.audit_dir, visual["path"]),
                identity,
                expected_sha256=visual["sha256"],
            ),
        }, self.benchmark.load_events(identity)

    def player_store(self, clip: str) -> Path:
        return self.archive / Path(clip).name / "annotations/tennis_scene"

    def pin_players(self) -> dict[str, Any]:
        pins = {}
        for clip in sorted(self.members("val") + self.members("test")):
            if self.player_status[clip] == "failed":
                pins[clip] = {"status": "original_player_reconstruction_failed"}
                continue
            if self.player_status[clip] != "generated":
                raise ValueError(f"Unknown player run status: {clip}")
            store = self.player_store(clip)
            index = read_json(store / "scene.json")
            pins[clip] = {
                "status": "generated",
                "source_sha256": index["source_sha256"],
                "triangulation": index["artifacts"]["player_triangulation"],
                "alignment": index["artifacts"]["camera_alignment"],
            }
        return pins

    def load_players(
        self, geometry: FixedCourtGeometry, pin: dict[str, Any]
    ) -> PinnedPlayers:
        identity = geometry.identity
        if pin["status"] == "original_player_reconstruction_failed":
            return PinnedPlayers(None, pin)
        store = self.player_store(identity.clip_id)
        index = read_json(store / "scene.json")
        source = index["source"]
        videos = source["videos"]
        if (
            pin["source_sha256"] != document_digest(source)
            or pin["source_sha256"] != index["source_sha256"]
            or source["clip_id"] != identity.clip_id
            or tuple(v["camera_id"] for v in videos) != identity.camera_ids
            or {v["camera_id"]: v["sha256"] for v in videos} != identity.video_sha256
            or any(
                (v["num_frames"], v["fps"], v["width"], v["height"])
                != (
                    identity.num_frames,
                    identity.fps,
                    *identity.source_size_wh,
                )
                for v in videos
            )
        ):
            raise ValueError(f"Player and ball timelines differ: {identity.clip_id}")
        nodes = ("player_triangulation", "camera_alignment")
        if any(
            pin[k] != index["artifacts"][n]
            for k, n in zip(("triangulation", "alignment"), nodes, strict=True)
        ):
            raise ValueError(f"Pinned player input changed: {identity.clip_id}")
        allowed = COURT_PLAYER_STAGES | {
            *nodes,
            "court_side",
            "player_association",
            "pose_estimation",
        }
        docs = _lineage(store, index, nodes)
        if any(
            node.split("/")[0] not in allowed
            or any(port.startswith(("ball_", "event_")) for port in doc["dependencies"])
            for node, doc in docs.items()
        ):
            raise ValueError(
                f"Ball or annotation ancestor in player inputs: {identity.clip_id}"
            )
        alignment: CameraAlignmentOutput = _load_component(
            store, index, nodes[1], "aligned_cameras", 1, CameraAlignmentOutput
        )
        triangulation: PlayerTriangulationOutput = _load_component(
            store, index, nodes[0], "player_skeletons", 1, PlayerTriangulationOutput
        )
        if alignment.geometry is None or triangulation.skeleton is None:
            raise ValueError(
                f"Pinned player geometry is incomplete: {identity.clip_id}"
            )
        cameras = alignment.geometry.cameras
        if tuple(c.camera_id for c in cameras) != identity.camera_ids:
            raise ValueError(f"Player camera ordering differs: {identity.clip_id}")
        gauge = next(
            (
                turn
                for turn in (False, True)
                if all(
                    all(
                        np.allclose(
                            getattr(a.half_turned(turn), key),
                            getattr(b, key),
                            rtol=0,
                            atol=1e-8,
                        )
                        for key in ("intrinsic", "rotation", "translation")
                    )
                    for a, b in zip(cameras, geometry.cameras, strict=True)
                )
            ),
            None,
        )
        if gauge is None:
            raise ValueError(
                f"Player skeleton and fixed ball cameras have incompatible geometry: {identity.clip_id}"
            )
        skeleton = triangulation.skeleton
        joints = skeleton.positions * np.array(
            [-1, -1, 1] if gauge else [1, 1, 1], np.float32
        )
        hips = [COCO_KP_IDX[name] for name in ("left_hip", "right_hip")]
        roots = joints[:, :, hips].mean(axis=2)
        root_valid = skeleton.valid[:, :, hips].all(axis=2)
        players = PlayerEvidence.from_pose(
            roots, root_valid, joints, skeleton.valid, None
        )
        receipt = {
            **pin,
            "half_turn_to_fixed_geometry": gauge,
            "landmark_frames": players.valid.sum(axis=(0, 1)).tolist(),
        }
        return PinnedPlayers(players, receipt)

    def prepare_clip(
        self, clip: str, directory: Path, player_pin: dict[str, Any]
    ) -> dict[str, Any]:
        geometry = self.geometry(clip)
        identity = geometry.identity
        row = self.evidence["clips"][clip]
        audit = self.audit["clips"][clip]
        if (
            row["frames_per_camera"] != identity.num_frames
            or tuple(audit["size_wh"]) != identity.source_size_wh
            or {c: v["sha256"] for c, v in audit["media"].items()}
            != identity.video_sha256
        ):
            raise ValueError(f"Detector and fixed geometry axes differ: {clip}")
        store = self.evidence_root / "store" / clip
        index = pinned_json(store / "scene.json", row["scene_index_sha256"])
        if (
            document_digest(index["source"]) != row["source_sha256"]
            or index["source_sha256"] != row["source_sha256"]
        ):
            raise ValueError(f"Detector artifact source differs: {clip}")
        directory.mkdir(parents=True, exist_ok=False)
        player = self.load_players(geometry, player_pin)
        player_sha = save_typed(
            directory / "players", player, PinnedPlayers, schema=PLAYER_SCHEMA
        )
        hashes = {}
        for camera in identity.camera_ids:
            det_node, pts_node = f"ball_detection/{camera}", f"ball_points/{camera}"
            docs = {}
            for node in (det_node, pts_node):
                ref = row["components"][node]["reference"]
                if ref != index["artifacts"][node]:
                    raise ValueError(f"Artifact pointer changed: {clip}/{node}")
                doc = read_component_descriptor(
                    store, ref, node=node, source_sha256=row["source_sha256"]
                )
                if (
                    doc["arrays"] != row["components"][node]["arrays"]
                    or doc["status"] != "complete"
                ):
                    raise ValueError(
                        f"Artifact arrays or status changed: {clip}/{node}"
                    )
                docs[node] = doc
            detector_doc, current_doc = docs[det_node], docs[pts_node]
            det_settings = detector_doc["identity"]["settings"]
            if (
                detector_doc["dependencies"]
                or current_doc["dependencies"]
                != {"detections": index["artifacts"][det_node]}
                or det_settings["checkpoint"]["sha256"]
                != self.plan["checkpoint_sha256"]
                or det_settings["config"] != self.evidence["config"]["ball_detection"]
                or current_doc["identity"]["settings"]["smoothing"]
                != self.evidence["config"]["ball_smoothing"]
            ):
                raise ValueError(
                    f"The detector/current identities do not match the fixed replay: {clip}/{camera}"
                )
            detector: BallDetectionOutput = _load_component(
                store, index, det_node, "ball_detections", 2, BallDetectionOutput
            )
            legacy: BallPointsV4 = _load_component(
                store, index, pts_node, "ball_points", 4, BallPointsV4
            )
            if (
                detector.evidence is None
                or detector.camera_id != camera
                or legacy.camera_id != camera
            ):
                raise ValueError(
                    f"Expected same-camera detector and current outputs: {clip}/{camera}"
                )
            if (
                detector.evidence.source_size_wh != identity.source_size_wh
                or not np.array_equal(
                    detector.evidence.selected_window_start
                    + detector.evidence.selected_time_index,
                    np.arange(identity.num_frames),
                )
            ):
                raise ValueError(
                    f"Native evidence provenance disagrees with the source axis: {clip}/{camera}"
                )
            media = self.media(identity, camera)
            verify_file(media, identity.video_sha256[camera])
            timestamps = read_video_timestamps(
                media, num_frames=identity.num_frames, size_wh=identity.source_size_wh
            )
            table = self.decoder.decode(detector.evidence, 8)
            valid = table.eligible[:, 0]
            model = ModelBallView(
                camera,
                table.uv_px[:, 0],
                valid,
                table.scores[:, 0],
                BallCandidatePool(
                    table.uv_px, table.valid, table.eligible, table.scores
                ),
                timestamps_seconds=timestamps,
            )
            model.validate_for(identity, camera)
            before_cpu, before_wall = time.process_time(), time.perf_counter()
            current = BallPointsModule(self.smoothing).process(
                BallPointsInput(
                    detector, identity.source_size_wh, identity.fps, self.decoder
                ),
            )
            cpu_s, wall_s = (
                time.process_time() - before_cpu,
                time.perf_counter() - before_wall,
            )
            for field in ("frame_indices", "observed", "uv_px", "confidence"):
                if not np.array_equal(getattr(current, field), getattr(legacy, field)):
                    raise ValueError(
                        f"Current no longer reproduces the archived {field}: {clip}/{camera}"
                    )
            info = current.selection
            if not np.array_equal(
                info.before_loess_uv_px,
                np.where(legacy.observed[:, None], detector.uv_px, 0),
            ):
                raise ValueError(
                    f"Current pre-LOESS observation differs: {clip}/{camera}"
                )
            selected = SelectedBall2D(
                camera,
                current.uv_px,
                current.observed,
                current.confidence,
                info.before_loess_uv_px,
            )
            trace = Trace(
                selected, info.selected_rank, info.reason, info.track_start, {}
            )
            hashes[camera] = save_typed(
                directory / camera,
                ReplayView(model, table, trace, cpu_s, wall_s),
                ReplayView,
                schema=VIEW_SCHEMA,
            )
        receipt = {
            "geometry_sha256": geometry.sha256,
            "detector_scene_sha256": row["scene_index_sha256"],
            "camera_sha256": hashes,
            "players_sha256": player_sha,
            "players": player.receipt,
        }
        write_json_atomic(directory / "prepared.json", receipt)
        return receipt

    def load_prepared(
        self,
        clip: str,
        directory: Path,
        receipt: dict[str, Any],
    ) -> tuple[ModelEvidence, tuple[ReplayView, ...], PinnedPlayers]:
        geometry = self.geometry(clip)
        manifest = EvidenceManifest(
            geometry.identity, self.plan["checkpoint_sha256"], receipt["camera_sha256"]
        )
        if (
            receipt["geometry_sha256"] != geometry.sha256
            or receipt["detector_scene_sha256"]
            != self.evidence["clips"][clip]["scene_index_sha256"]
            or receipt != read_json(directory / "prepared.json")
        ):
            raise ValueError(f"The prepared clip changed: {clip}")
        views = tuple(
            load_typed(
                directory / cam, ReplayView, schema=VIEW_SCHEMA, expected_sha256=sha
            )
            for cam, sha in (
                (cam, manifest.camera_sha256[cam])
                for cam in geometry.identity.camera_ids
            )
        )
        model = ModelEvidence(
            manifest, document_digest(manifest), tuple(view.model for view in views)
        )
        players = load_typed(
            directory / "players",
            PinnedPlayers,
            schema=PLAYER_SCHEMA,
            expected_sha256=receipt["players_sha256"],
        )
        return model, views, players


def source_diagonal_scale(size_wh: tuple[int, int]) -> float:
    return math.hypot(*size_wh) / math.hypot(1920, 1080)


def prepare_split(
    fixed: FixedInputs, directory: Path, split: str, player_pins: dict[str, Any]
) -> dict[str, Any]:
    """Prepare every fixed member and publish a receipt only after the split is complete."""
    directory.mkdir(parents=True, exist_ok=False)
    clips = fixed.members(split)
    receipts = {}
    for clip in sorted(
        clips, key=lambda name: (fixed.geometry(name).identity.num_frames, name)
    ):
        started = time.perf_counter()
        receipts[clip] = fixed.prepare_clip(clip, directory / clip, player_pins[clip])
        print(
            f"Prepared {split} {clip} ({len(receipts)}/{len(clips)}) in {time.perf_counter() - started:.1f}s",
            flush=True,
        )
    manifest = {
        "split": split,
        "plan_sha256": dual_sha256(BUNDLE / "plan.json"),
        "production_config_sha256": dual_sha256(PIPELINE),
        "input_code_sha256": dual_sha256(Path(__file__)),
        "player_pins": player_pins,
        "clips": receipts,
    }
    write_json_atomic(directory / "manifest.json", manifest)
    return manifest


def load_preparation(fixed: FixedInputs, directory: Path, split: str) -> dict[str, Any]:
    manifest: dict[str, Any] = read_json(directory / "manifest.json")
    if (
        manifest["split"] != split
        or manifest["plan_sha256"] != dual_sha256(BUNDLE / "plan.json")
        or manifest["input_code_sha256"] != dual_sha256(Path(__file__))
        or manifest["production_config_sha256"] != dual_sha256(PIPELINE)
        or set(manifest["clips"]) != set(fixed.members(split))
    ):
        raise ValueError(
            "The prepared split is incomplete or uses different inputs or code"
        )
    return manifest


def input_arguments(parser: Any) -> None:
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--geometry-root", type=Path, required=True)
    parser.add_argument("--archived-clips", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    input_arguments(parser)
    args = parser.parse_args()
    fixed = FixedInputs(args.evidence_root, args.geometry_root, args.archived_clips)
    prepare_split(fixed, args.output, "val", fixed.pin_players())


if __name__ == "__main__":
    main()
