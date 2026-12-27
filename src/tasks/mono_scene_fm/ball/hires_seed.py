"""Pack only E012 camera-local raw peaks for E020. Run once on the local CPU."""

import argparse
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256

from ..features.inputs import VideoInputs
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import SOURCE_SIZE, Arrays
from ..skeleton.tracks import Component
from .build import EVIDENCE, REPLAY
from .store import CHECKPOINT

SEED_SHA = "d4f6bfe1a7b9779e185ecc4dba6fe10513c080dc1a1fa83cad857d17819195f5"


def pack(source: VideoInputs, root: Path, output: Path) -> None:
    root = root.resolve(strict=True)
    manifest = FileRef(
        root / "verified-evidence/evidence-manifest.json", EVIDENCE
    ).read_json()
    replay = FileRef(root / "replay-inputs.json", REPLAY).read_json()
    if manifest["replay_inputs_sha256"] != REPLAY:
        raise ValueError("Incompatible evidence")
    arrays: Arrays = {}
    for row in source.rows:
        key = "video_000/" + row["clip"]
        clip = manifest["clips"][key]
        camera = row["camera"]
        node = "ball_detection/" + camera
        record = clip["components"][node]
        (video,) = (
            v
            for v in replay["clips"][key]["source"]["videos"]
            if v["camera_id"] == camera
        )
        ref = FileRef.from_manifest(root / "store" / key, record["reference"])
        doc = ref.read_json()
        component = Component(ref.path, doc)
        identity = doc["identity"]
        raw = component.payload["evidence"]
        if (
            clip["split"] != row["split"]
            or video["sha256"] != source.hashes[row["media"]]
            or video["num_frames"] != row["num_frames"]
            or doc["status"] != "complete"
            or doc["node"] != node
            or doc["dependencies"]
            or identity["dependencies"]
            or identity["scope"] != camera
            or identity["settings"]["checkpoint"]["sha256"] != CHECKPOINT
            or identity["settings"]["config"] != replay["config"]["ball_detection"]
            or doc["arrays"] != record["arrays"]
            or tuple(raw["source_size_wh"]) != SOURCE_SIZE
            or not np.array_equal(
                component.get("frame_indices"), np.arange(row["num_frames"])
            )
        ):
            raise ValueError(f"Invalid E012 evidence for {key}/{camera}")
        for name in ("uv_px", "scores", "valid"):
            arrays[row["file"] + "/" + name] = component.array(raw["candidate_" + name])
    with publish(output, file=True) as path:
        with path.open("wb") as handle:
            np.savez(handle, **arrays)
        FileRef(path, SEED_SHA).verify()
        print(file_sha256(path), path.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pack(VideoInputs(args.data), args.evidence, args.output)
