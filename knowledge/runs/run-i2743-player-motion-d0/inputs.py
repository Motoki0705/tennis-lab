"""Pin benchmark metadata and read only the arrays used by the validation diagnostic."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.geometry.triangulation import PinholeCamera

BENCHMARK = Path("data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5")
V5_SHA = "50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7"
SPLITS = ("train", "val", "test")
NODES = (
    "multiview_scene_inputs",
    "body_view_selection",
    "gvhmr",
    "body_placement",
    "scene_assembly",
    "event_detection",
)
CAMERAS = ("cam0", "cam1", "cam2", "cam3")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_hash(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def read_json(path: Path, expected: str | None = None) -> Any:
    data = path.read_bytes()
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return json.loads(data)


def json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def freeze(root: Path) -> dict[str, Any]:
    """Freeze references from the indices, without loading any scene results."""
    manifest = read_json(root / "manifest.json", V5_SHA)
    v3_path = root.parent / "multiview-v3" / "manifest.json"
    v3 = read_json(v3_path)
    splits = {name: manifest["splits"][name]["clip_ids"] for name in SPLITS}
    if list(map(len, splits.values())) != [47, 11, 11] or any(
        ids != v3["splits"][name]["clip_ids"] for name, ids in splits.items()
    ):
        raise ValueError("Unexpected split membership")
    split_of = {clip: name for name, ids in splits.items() for clip in ids}
    if len(split_of) != 69 or set(split_of) != {
        c["clip_id"] for c in manifest["clips"]
    }:
        raise ValueError("Splits must partition all 69 clips")
    older = {c["clip_id"]: c for c in v3["clips"]}
    clips = []
    for clip in manifest["clips"]:
        clip_id = clip["clip_id"]
        split = split_of[clip_id]
        info = read_json(root / clip["clip_json"]["path"], clip["clip_json"]["sha256"])
        scene = read_json(root / clip["scene"]["path"], clip["scene"]["sha256"])
        prior = older[clip_id]["scene"]
        old_scene = read_json(v3_path.parent / prior["path"], prior["sha256"])
        components = {n: scene["artifacts"][n] for n in NODES}
        if any(
            components[n] != old_scene["artifacts"][n]
            for n in ("body_placement", "gvhmr")
        ):
            raise ValueError(f"v3/v5 body pins differ for {clip_id}")
        if (
            list(CAMERAS) != info["camera_ids"]
            or clip["frames"] != info["num_frames"]
            or clip["fps"] != info["fps"]
            or scene["source_sha256"] != clip["scene"]["source_sha256"]
            or scene["source"]["clip_id"] != clip_id
        ):
            raise ValueError(f"Timeline/source mismatch for {clip_id}")
        archive = clip["exports"]["scene/scene"]
        if archive["sha256"] != scene["exports"]["scene"]["files"]["scene"]["sha256"]:
            raise ValueError(f"Archive pointer mismatch for {clip_id}")
        cameras = []
        for video, raw, source in zip(
            clip["cameras"], info["cameras"], scene["source"]["videos"], strict=True
        ):
            if (
                video["camera_id"] != raw["camera_id"]
                or raw["camera_id"] != source["camera_id"]
                or video["num_frames"] != info["num_frames"]
                or video["fps"] != info["fps"]
                or video["sha256"] != source["sha256"]
                or raw["source_frame_end"] - raw["source_frame_start"] + 1
                != clip["frames"]
            ):
                raise ValueError(f"Camera source mismatch for {clip_id}")
            cameras.append(
                {
                    **video,
                    **{
                        k: raw[k]
                        for k in (
                            "source_fps",
                            "source_frame_start",
                            "source_frame_end",
                            "offset_sec",
                        )
                    },
                }
            )
        clips.append(
            {
                "clip_id": clip_id,
                "split": split,
                "fps": clip["fps"],
                "clip_frame_half_open": [0, clip["frames"]],
                "global_seconds": [info["global_start_sec"], info["global_end_sec"]],
                "source_sha256": scene["source_sha256"],
                "clip_json": clip["clip_json"],
                "index": clip["scene"],
                "scene": archive,
                "scene_metadata": clip["exports"]["scene/metadata"],
                "event_annotation_sha256": clip["ball_events"]["annotation_sha256"],
                "cameras": cameras,
                "components": components,
            }
        )
    minimum_separation: float | None = None
    cross_split_source_overlap = []
    for i, left in enumerate(clips):
        for right in clips[i + 1 :]:
            if left["split"] == right["split"]:
                continue
            a, b = sorted((left["global_seconds"], right["global_seconds"]))
            separation = b[0] - a[1]
            if minimum_separation is None or separation < minimum_separation:
                minimum_separation = separation
            for lc, rc in zip(left["cameras"], right["cameras"], strict=True):
                if max(lc["source_frame_start"], rc["source_frame_start"]) <= min(
                    lc["source_frame_end"], rc["source_frame_end"]
                ):
                    cross_split_source_overlap.append(
                        [left["clip_id"], right["clip_id"], lc["camera_id"]]
                    )
    identity = {
        k: manifest["player_identities"][k]
        for k in ("identity_registry", "player_identity_links")
    }
    for ref in identity.values():
        check_hash(root / ref["path"], ref["sha256"])
    return {
        "schema": "meiji_player_motion_evaluation_v1",
        "benchmark_id": manifest["benchmark_id"],
        "benchmark_manifest_sha256": V5_SHA,
        "v3_manifest_sha256": sha256(v3_path),
        "benchmark_scene_version": manifest["scene_schema_version"],
        "splits": splits,
        "body_placement_and_gvhmr_refs_equal_to_v3": len(clips),
        "identity": identity,
        "clips": clips,
        "camera_order": CAMERAS,
        "cross_split_source_frame_overlaps": cross_split_source_overlap,
        "earliest_cross_split_global_separation_s": minimum_separation,
        "test_results_opened": False,
    }


def write_manifest(manifest: dict[str, Any], path: Path) -> None:
    """Keep the complete ordered manifest under the run's single-file size limit."""
    header = {key: value for key, value in manifest.items() if key != "clips"}
    # Component identity is preserved by the descriptor SHA, which covers the
    # execution key and output schema too. Paths are resolved via the pinned index.
    clips = []
    for entry in manifest["clips"]:
        clip = {**entry}
        clip["components"] = {
            key: {k: ref[k] for k in ("artifact_id", "sha256")}
            for key, ref in entry["components"].items()
        }
        clips.append(
            json.dumps(clip, sort_keys=True, separators=(",", ":"), allow_nan=False)
        )
    prefix = json_bytes(header).decode().rstrip()
    path.write_text(
        prefix[:-1] + ',\n  "clips": [\n    ' + ",\n    ".join(clips) + "\n  ]\n}\n"
    )


class Artifact:
    def __init__(self, store: Path, ref: dict[str, Any], source_sha: str) -> None:
        self.path = store / ref["path"]
        self.doc = read_json(self.path, ref["sha256"])
        self.payload = self.doc["payload"]
        for key, field in (
            ("artifact_id", "artifact_id"),
            ("execution_key", "execution_key"),
            ("schema", "output_schema"),
            ("version", "output_version"),
        ):
            if self.doc[field] != ref[key]:
                raise ValueError(f"{field} does not match its reference: {self.path}")
        if self.doc["source_sha256"] != source_sha or self.doc["status"] != "complete":
            raise ValueError(f"Incompatible source/status: {self.path}")

    def array(self, entry: dict[str, str], *, mmap: bool = False) -> np.ndarray:
        name = entry["array"]
        info = self.doc["arrays"][name]
        path = self.path.parent / name
        if not mmap:
            check_hash(path, info["sha256"])
        value = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
        if value.shape != tuple(info["shape"]) or str(value.dtype) != info["dtype"]:
            raise ValueError(f"Array metadata differs: {path}")
        return value

    def arrays(self, fields: dict[str, Any], *names: str) -> dict[str, np.ndarray]:
        return {name: self.array(fields[name]) for name in names}


def clip_artifact(root: Path, clip: dict[str, Any], key: str) -> Artifact:
    return Artifact(
        (root / clip["index"]["path"]).parent,
        clip["components"][key],
        clip["source_sha256"],
    )


SCENE_FIELDS = (
    "player_track_ids",
    "player_observed",
    "player_valid",
    "player_heading_valid",
    "player_smpl_valid",
    "player_position",
    "player_yaw",
    "smpl_body_pose",
    "smpl_global_orient",
    "smpl_betas",
    "player_rejection_code",
    "player_kp_3d",
    "player_kp_3d_vis",
    "player_frame_global_id_index",
    "player_identity_status",
    "ball_event_kind",
    "ball_event_status",
    "ball_event_frame",
    "ball_event_side",
    "fps",
    "num_frames",
    "width",
    "height",
)


def read_scene(root: Path, clip: dict[str, Any]) -> dict[str, np.ndarray]:
    if clip["split"] != "val":
        raise ValueError(f"D0 evaluation is validation-only: {clip['clip_id']}")
    with np.load(root / clip["scene"]["path"], allow_pickle=False) as archive:
        scene = {key: archive[key] for key in SCENE_FIELDS}
    if (
        scene["fps"].item() != clip["fps"]
        or scene["num_frames"].item() != clip["clip_frame_half_open"][1]
    ):
        raise ValueError("Scene timeline differs from fixed manifest")
    return scene


def read_cameras(frozen: Artifact) -> tuple[PinholeCamera, ...]:
    records = frozen.payload["alignment"]["geometry"]["cameras"]
    if tuple(v["camera_id"] for v in records) != CAMERAS:
        raise ValueError("Camera order differs from fixed manifest")
    return tuple(
        PinholeCamera(
            v["camera_id"], **frozen.arrays(v, "intrinsic", "rotation", "translation")
        )
        for v in records
    )


def upstream(
    clip: dict[str, Any], frozen: Artifact, stores: Path
) -> tuple[Artifact, Artifact, list[tuple[Artifact, Artifact]]]:
    """Resolve the known #2446 parent stores, then require the exact pinned refs."""
    pins = frozen.payload["pins"]
    clip_id, source_sha = clip["clip_id"], clip["source_sha256"]
    candidates = (
        stores / "parent-1739-issue-2444-primary/i2444/refine/timing/meiji4" / clip_id
    )
    tracks = stores / "parent-1739-issue-2445-primary/i2445/integrated/meiji4" / clip_id
    detections = (
        stores
        / "parent-2278-issue-2363-primary/i2363/i2363-all-v1/inputs/dataset/videos/video_000/clips"
        / clip_id.split("/")[-1]
        / "annotations/tennis_scene"
    )
    can = Artifact(candidates, pins["candidates"], source_sha)
    trk = Artifact(tracks, pins["tracking"], source_sha)
    if (
        trk.doc["provenance"]["frame_pose_candidates"] != pins["candidates"]
        or can.doc["provenance"]["observations"] != pins["observations"]
    ):
        raise ValueError(f"Upstream lineage disagrees with frozen inputs: {clip_id}")
    per_view = []
    for camera in CAMERAS:
        det = pins["observations"][f"person_detection/{camera}"]
        pos = pins["observations"][f"person_pose_features/{camera}"]
        detector, pose = (
            Artifact(detections, det, source_sha),
            Artifact(detections, pos, source_sha),
        )
        if (
            detector.payload["camera_id"] != camera
            or pose.payload["camera_id"] != camera
        ):
            raise ValueError("2D observation camera mismatch")
        if pose.doc["dependencies"]["detections"] != det:
            raise ValueError("Pose does not use the pinned detector rows")
        per_view.append((detector, pose))
    return can, trk, per_view
