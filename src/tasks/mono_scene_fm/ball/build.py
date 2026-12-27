"""Extract raw pre-gate NMS peaks for the pinned train/val views of match_001."""

import argparse
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import SOURCE_SIZE, STEP, resize_pixels, timetable
from ..skeleton.tracks import Component
from .store import CHECKPOINT, THRESHOLD, VERSION

EVIDENCE = "3e52a9d059ff633dc1db49b96e5a5f58494b7618f83d9e51eb15fac916c9b25d"
REPLAY = "7b25f1b3a9a3d1d3e3899026c74be8bcf1d446e7bef3b59231fac32a627d5d6d"


def select(
    uv: np.ndarray, score: np.ndarray, valid: np.ndarray, frame: np.ndarray
) -> np.ndarray:
    """Highest valid peak per frame, breaking ties by original NMS order."""
    if (
        score.ndim != 2
        or score.shape[1] == 0
        or uv.shape != (*score.shape, 2)
        or valid.shape != score.shape
        or valid.dtype != bool
        or not np.isfinite(uv).all()
        or not np.isfinite(score).all()
        or np.any((score < 0) | (score > 1))
        or np.any((frame < 0) | (frame >= len(score)))
    ):
        raise ValueError("Invalid raw ball peaks or source frames")
    best = np.where(valid, score, -1).argmax(axis=1)[frame]
    xy = uv[frame, best]
    confidence = score[frame, best]
    ok = (
        valid[frame, best]
        & (confidence >= THRESHOLD)
        & ((xy >= 0) & (xy < SOURCE_SIZE)).all(-1)
    )
    result: np.ndarray = np.zeros((len(frame), 4), np.float32)
    result[ok, :2] = resize_pixels(xy[ok])
    result[ok, 2] = confidence[ok]
    result[ok, 3] = 1
    return result


def build_view(
    source: VideoInputs, row: Row, root: Path, manifest: Row, replay: Row, output: Path
) -> Row:
    camera = row["camera"]
    key = "video_000/" + row["clip"]
    clip = manifest["clips"][key]
    videos = replay["clips"][key]["source"]["videos"]
    (video,) = (v for v in videos if v["camera_id"] == camera)
    node = "ball_detection/" + camera
    record = clip["components"][node]
    ref = FileRef.from_manifest(root / "store" / key, record["reference"])
    doc = ref.read_json()
    identity = doc["identity"]
    cfg = replay["config"]
    component = Component(ref.path, doc)
    raw = component.payload["evidence"]
    n = row["num_frames"]
    if (
        row["split"] not in ("train", "val")
        or clip["split"] != row["split"]
        or video["sha256"] != source.hashes[row["media"]]
        or (video["width"], video["height"]) != SOURCE_SIZE
        or tuple(raw["source_size_wh"]) != SOURCE_SIZE
        or video["num_frames"] != n
        or clip["frames_per_camera"] != n
        or doc["node"] != node
        or doc["status"] != "complete"
        or doc["source_sha256"] != clip["source_sha256"]
        or doc["dependencies"]
        or identity["dependencies"]
        or identity["scope"] != camera
        or component.payload["camera_id"] != camera
        or component.payload["score_semantics"] != "model_score"
        or doc["arrays"] != record["arrays"]
        or identity["implementation"] != cfg["implementation"]
        or identity["settings"]["checkpoint"]["sha256"] != CHECKPOINT
        or identity["settings"]["config"] != cfg["ball_detection"]
        or cfg["ball_detection"]["score_threshold"] != THRESHOLD
        or not np.array_equal(component.get("frame_indices"), np.arange(n))
    ):
        raise ValueError(f"{key}/{camera}: ball provenance mismatch")
    table = source.read(row)
    expected = timetable(table["pts"][0] + STEP * np.arange(n, dtype=np.int64))
    if any(
        not np.array_equal(table[k], expected[k]) for k in ("frame", "pts", "seconds")
    ):
        raise ValueError("Unexpected 30 Hz timeline")
    score = component.array(raw["candidate_scores"])
    if score.shape != (n, cfg["ball_detection"]["candidates"]["max_candidates"]):
        raise ValueError("Incomplete ball timeline")
    points = select(
        component.array(raw["candidate_uv_px"]),
        score,
        component.array(raw["candidate_valid"]),
        table["frame"],
    )
    path = output / row["file"]
    np.savez(path, frame=table["frame"], pts=table["pts"], points=points)
    return dict(
        file=path.name,
        sha256=file_sha256(path),
        input_sha256=row["sha256"],
        video_sha256=video["sha256"],
        detection_sha256=ref.sha256,
    )


def build(source: VideoInputs, root: Path, output: Path) -> None:
    root = root.resolve(strict=True)
    manifest = FileRef(
        root / "verified-evidence/evidence-manifest.json", EVIDENCE
    ).read_json()
    replay = FileRef(root / "replay-inputs.json", REPLAY).read_json()
    if manifest["replay_inputs_sha256"] != REPLAY:
        raise ValueError("Incompatible detection manifest")
    with publish(output) as pending:
        rows = [
            build_view(source, row, root, manifest, replay, pending)
            for row in source.rows
        ]
        save_json(
            dict(
                version=VERSION,
                inputs_sha256=INPUT_SHA,
                checkpoint_sha256=CHECKPOINT,
                evidence_sha256=EVIDENCE,
                replay_sha256=REPLAY,
                threshold=THRESHOLD,
                examples=rows,
            ),
            pending / "manifest.json",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    inputs = VideoInputs(args.data)
    build(inputs, args.evidence, args.output or inputs.inputs.parent / VERSION)
