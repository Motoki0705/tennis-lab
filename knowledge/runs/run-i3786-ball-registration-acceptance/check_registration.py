"""Verify and register the generated cameras using the separate runtime root."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from unittest.mock import patch

from src.tasks.annotation.configuration import configure_local_videos
from src.tasks.annotation.local_videos import LocalVideoConfigurationReceipt
from src.tasks.annotation.scene_workflow import SceneAnnotationWorkflow
from src.tasks.base.annotation.artifacts import read_document
from src.tasks.base.annotation.reproducibility import checkout_identity
from src.tasks.base.annotation.worker_decision import load_worker_decision
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_pipeline import ball
from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
from src.utils.checksum import dual_sha256

EXPECTED_PRODUCER = "906d7cd1b83a6313aeee9d83005fb5b1a23a8f96"
CLIPS = ("clip_000", "clip_001", "clip_033")


class Registered(Exception):
    def __init__(self, details: dict) -> None:
        super().__init__("Registered cameras; stop before worker launch")
        self.details = details


class RegisterOnly(SceneAnnotationWorkflow):
    def annotate(self, **_options):
        request = self.request
        reference = configure_local_videos(
            self.layout, request.configuration, annotation_policy=request.policy
        )
        receipt = read_document(self.layout, reference, LocalVideoConfigurationReceipt)
        videos = request.configuration.videos
        if len(videos) != len(receipt.registrations) or len(videos) != 4:
            raise ValueError("Unexpected registered camera count")
        raise Registered(
            {
                "plan_sha256": receipt.plan.digest,
                "frames": {
                    video.annotation.source.camera_id: len(video.annotation.frames)
                    for video in videos
                },
                "model": request.configuration.campaign.agent_model,
                "effort": request.configuration.campaign.agent_effort,
            }
        )


def registration_files(parent: Path) -> dict[str, str]:
    progress_path = parent / ".match_001-build" / "progress.json"
    ledger = json.loads(progress_path.read_bytes())
    code = ledger["identity"]["code"]
    if code != [EXPECTED_PRODUCER, hashlib.sha256(b"").hexdigest()]:
        raise ValueError("Unexpected reconstruction producer")
    if tuple(ledger["identity"]["clips"]) != CLIPS:
        raise ValueError("Unexpected reconstruction selection")
    stages = ledger["stages"]
    failure = stages["ball_2d/clip_000"]
    if failure["status"] != "failed" or failure["error_type"] != "ValidationError":
        raise ValueError("Unexpected annotation stopping stage")
    complete = {
        "match_inputs", "court_seeds", "shared_court", "observations", "court_side", "upstream_scenes",
        *(f"media/{clip}" for clip in CLIPS),
        *(f"tracking/{clip}" for clip in CLIPS),
    }
    files: dict[str, str] = {}
    for name in sorted(complete):
        row = stages[name]
        if row["status"] != "complete":
            raise ValueError(f"Expected completed {name} stage")
        for relative, expected in row["files"].items():
            if not (name.startswith("media/") or name == "match_inputs" and relative.endswith("/match.json")):
                continue
            path = parent / relative
            if relative in files and files[relative] != expected:
                raise ValueError(f"Conflicting checked-out artifact {relative}")
            if relative not in files and (
                path.resolve() != path or not path.is_relative_to(parent)
                or dual_sha256(path) != expected
            ):
                raise ValueError(f"Completed stage artifact differs: {relative}")
            files[relative] = expected
    return files


def main() -> None:
    root = Path("outputs/issue-3786").resolve(strict=True)
    source_root = root / "complete"
    source = MatchLayout(source_root / ".match_001-build" / "working" / "match_001")
    probe = MatchLayout(root / "ball-registration-confirmed" / source.match_id)
    checked = registration_files(source_root)
    print(json.dumps({"checked_registration_inputs": len(checked), "producer": EXPECTED_PRODUCER}), flush=True)
    clips = prepare_video_inputs(source.root)
    binary = shutil.which("codex")
    if binary is None:
        raise ValueError("Codex binary is unavailable")
    current = checkout_identity(Path.cwd())
    decision = load_worker_decision()
    reports = {}
    with patch.object(ball, "SceneAnnotationWorkflow", RegisterOnly):
        for clip in clips:
            try:
                ball.annotate_ball(
                    probe, clip.media.source, worker=decision, binary=binary,
                    scope_id="match-registration-3786",
                    code=current, additional_storage_bytes=3072 * 1024**2,
                )
            except Registered as result:
                reports[clip.inputs.record.clip_name] = result.details
                print(json.dumps({"clip": clip.inputs.record.clip_name, **result.details}), flush=True)
            else:
                raise ValueError("Registration must end before worker launch")
    print(json.dumps({"status": "passed", "source_commit": current[0], "registered": reports, "codex_turns": 0}), flush=True)


if __name__ == "__main__":
    main()
