"""Top candidates of the standard i935 detector from the pinned #2741 replay."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from src.tasks.ball_detection.evaluation.top_point.cases import SOURCE_SIZE, Case
from src.tasks.ball_detection.evaluation.top_point.predictions import (
    TopPoints,
    top_candidates,
)
from src.tennis_scene.analytics.ingest.input_files import FileRef

EVIDENCE_SHA256 = "3e52a9d059ff633dc1db49b96e5a5f58494b7618f83d9e51eb15fac916c9b25d"
REPLAY_SHA256 = "7b25f1b3a9a3d1d3e3899026c74be8bcf1d446e7bef3b59231fac32a627d5d6d"
CHECKPOINT_SHA256 = "37f4c59aead00062829280ad591b3874886978891104a290f704a2c33c3c1b36"


class SavedCandidates:
    """The replay ran on the original videos at their native frame rate."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.evidence = FileRef(
            root / "verified-evidence/evidence-manifest.json", EVIDENCE_SHA256
        ).read_json()
        self.replay = FileRef(root / "replay-inputs.json", REPLAY_SHA256).read_json()
        checkpoint = self.replay["config"]["checkpoint"]
        if checkpoint["sha256"] != CHECKPOINT_SHA256 or self.evidence["replay_inputs_sha256"] != REPLAY_SHA256:
            raise ValueError("The saved candidates do not come from i935")
        self.checkpoint: dict[str, str] = {k: checkpoint[k] for k in ("path", "sha256")}
        self.settings: dict[str, Any] = dict(
            source="saved_candidates", evidence_sha256=EVIDENCE_SHA256,
            replay_sha256=REPLAY_SHA256, ball_detection=self.replay["config"]["ball_detection"],
            score_threshold_applied=False, trajectory_gate_applied=False,
        )

    def read(self, case: Case) -> TopPoints:
        clip = f"video_000/{case.clip}"
        node = f"ball_detection/{case.camera}"
        videos = self.replay["clips"][clip]["source"]["videos"]
        (video,) = (v for v in videos if v["camera_id"] == case.camera)
        record = self.evidence["clips"][clip]["components"][node]
        reference = FileRef.from_manifest(self.root / "store" / clip, record["reference"])
        document = reference.read_json()
        payload = document["payload"]
        candidates = payload["evidence"]
        if (
            video["sha256"] != case.media_sha256
            or video["num_frames"] != case.num_frames
            or document["node"] != node
            or document["status"] != "complete"
            or document["identity"]["settings"]["checkpoint"]["sha256"] != CHECKPOINT_SHA256
            or payload["camera_id"] != case.camera
            or payload["score_semantics"] != "model_score"
            or tuple(candidates["source_size_wh"]) != SOURCE_SIZE
        ):
            raise ValueError(f"{case.key}: saved candidates belong to another view or detector")

        def array(entry: dict[str, str]) -> np.ndarray:
            name = entry["array"]
            path = FileRef.from_manifest(
                reference.path.parent, dict(path=name, sha256=document["arrays"][name]["sha256"])
            ).verify()
            data: np.ndarray = np.load(path, allow_pickle=False)
            return data

        if not np.array_equal(array(payload["frame_indices"]), np.arange(case.num_frames)):
            raise ValueError(f"{case.key}: saved candidates do not cover every source frame")
        return top_candidates(
            array(candidates["candidate_uv_px"]), array(candidates["candidate_scores"]),
            array(candidates["candidate_valid"]), case.frame,
        )

    def predict(self, cases: tuple[Case, ...]) -> Iterator[tuple[Case, TopPoints]]:
        for case in cases:
            yield case, self.read(case)
