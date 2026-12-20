from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.player_association.appearance.encoders import (
    CLIP_REID_NORMALIZATION_VERSION,
)
from src.tasks.player_detection.annotation.pose import runner
from src.tasks.player_detection.annotation.pose.reader import PlayerPoseStore
from src.tasks.player_detection.annotation.pose.reviews import (
    accept_review,
)
from src.tasks.player_detection.annotation.pose.selection import (
    initialize,
)
from src.tasks.player_detection.annotation.pose.storage import (
    clip_root,
    digest,
    read_json,
    write_json,
    write_npz,
)
from tests.support.tasks.player_detection.pose_campaign import raw_tracks
from tests.support.tasks.player_detection.pose_campaign import store as store
from tests.unit.tasks.ball_detection.data.datasets.test_dataset import (
    meiji_4cam_root as meiji_4cam_root,
)


@pytest.mark.parametrize("service_tier", [None, "fast"])
def test_real_images_fake_codex_and_publication(
    store: BallDataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    service_tier: str | None,
) -> None:
    import tomllib

    import torch

    from src.submodules.models import Pose2DResult
    from src.tasks.player_detection.annotation.pose import selected_pose
    from src.tasks.player_detection.annotation.pose.publication import publish

    fake = tmp_path / "fake-codex"
    fake.write_text("""#!/usr/bin/env python3
import sys,json,re
from pathlib import Path
Path('captured-argv.json').write_text(json.dumps(sys.argv))
prompt=sys.stdin.read()
packet=json.loads(Path(re.search(r"packet: ([^\\n]+)",prompt).group(1)).read_text())
segments=[]
for t in packet['tracks']:
    segments.append({'raw_track_id':t['raw_track_id'],'start_frame':t['first_frame'],'stop_frame':t['last_frame']+1,'role':'player','player_id':'player_1','evidence_frames':[t['first_frame']],'reason':'reviewed clothing and motion'})
result={'clip_id':packet['clip']['clip_id'],'raw_tracks_sha256':packet['raw_tracks_sha256'],'status':'approved','reviewed_sheets':packet['required_frame_sheets'],'segments':segments,'notes':''}
Path(sys.argv[sys.argv.index('-o')+1]).write_text(json.dumps(result))
print(json.dumps({'type':'thread.started','thread_id':'fake-test'}))
print(json.dumps({'type':'turn.completed'}))
""")
    fake.chmod(0o755)
    campaign = tmp_path / "campaign"
    asset = tmp_path / "weight"
    asset.write_bytes(b"fake fixture")
    config = {
        "image_root": str(tmp_path / "data/ball_detection/web"),
        "source": "web",
        "dataset": str(tmp_path / "poses"),
        "project_root": str(tmp_path),
        "presence_threshold": 0.4,
        "assets": {"vitpose": str(asset)},
        "cuda_memory_fraction": 0.5,
        "chunk_frames": 2,
        "codex_binary": str(fake),
        "codex_home": str(tmp_path),
        "model": "gpt-6.1-sol",
        "effort": "max",
        "review_timeout_seconds": 30,
        "review_attempts": 2,
        "review_parallel": 1,
    }
    if service_tier is not None:
        config["service_tier"] = service_tier
    plan = initialize(campaign, config)
    root = clip_root(campaign, 0)
    root.mkdir(parents=True)
    raw = raw_tracks()
    raw.pop("keypoints")
    write_npz(root / "tracks.npz", **raw)

    write_json(
        root / "input.json",
        {
            "clip_id": store.clips[0].clip_id,
            "shard_sha256": store.read_clip(store.clips[0].clip_id).shard_sha256,
        },
    )
    write_json(
        root / "generation.json",
        {
            "clip_reid_normalization": CLIP_REID_NORMALIZATION_VERSION,
            "status": "complete",
            "clip_id": store.clips[0].clip_id,
            "frame_count": 4,
            "raw_tracks": 2,
            "files": {f: digest(root / f) for f in ("tracks.npz", "input.json")},
        },
    )
    result = runner.review_clip(campaign, 0)
    assert result["status"] == "approved"
    argv = read_json(root / "review/attempt-000/captured-argv.json")
    overrides = {}
    for flag, value in zip(argv, argv[1:], strict=False):
        if flag == "-c":
            overrides.update(tomllib.loads(value))
    assert overrides["model_reasoning_effort"] == "max"
    assert overrides.get("service_tier") == service_tier
    enabled = [
        value for flag, value in zip(argv, argv[1:], strict=False) if flag == "--enable"
    ]
    assert ("fast_mode" in enabled) == (service_tier == "fast")
    with pytest.raises(RuntimeError, match="not approved"):
        PlayerPoseStore(tmp_path / "poses", store).read_clip(
            plan["clips"][0]["clip_id"]
        )
    with pytest.raises(FileNotFoundError):
        publish(campaign, 0)

    class Pose:
        def predict(self, request: object) -> Pose2DResult:
            return Pose2DResult(torch.ones(1, 17, 3))

        def unload(self) -> None:
            pass

    monkeypatch.setenv("TENNIS_RUN_ID", "fixture")
    monkeypatch.setenv("TENNIS_GPU_RESOURCE", "all")
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda _: None)
    monkeypatch.setattr(selected_pose, "pose_model", lambda _: Pose())
    raw_hash = digest(root / "tracks.npz")
    selected_pose.generate_selected_pose(campaign, 0)
    sheet = root / "evidence/frames-000000-000004.jpg"
    original = sheet.read_bytes()
    sheet.write_bytes(b"x" * len(original))
    with pytest.raises(ValueError, match="Artifact changed|evidence"):
        publish(campaign, 0)
    assert (
        read_json(tmp_path / "poses/manifest.json")["clips"][0]["pose_status"]
        == "pose_pending"
    )
    sheet.write_bytes(original)
    publish(campaign, 0)
    assert digest(root / "tracks.npz") == raw_hash
    loaded = PlayerPoseStore(tmp_path / "poses", store).read_clip(
        plan["clips"][0]["clip_id"]
    )
    assert loaded is not None and loaded["player_ids"].tolist() == ["player_1"]
    assert loaded["observed"].all()
    launch = read_json(root / "review/attempt-000/launch.json")
    assert launch["model"] == "gpt-6.1-sol"
    assert launch["effort"] == "max"
    assert launch["service_tier"] == service_tier
    assert len(list((root / "evidence").glob("frames-*.jpg"))) == 1
    path = root / "review/attempt-000/result.json"
    assert (
        accept_review(campaign, 0, path, ["frames-000000-000004.jpg"])["status"]
        == "approved"
    )
    held = read_json(path)
    held["status"] = "needs_review"
    held["segments"][0].update(role="unknown", player_id=None)
    write_json(root / "held.json", held)
    with pytest.raises(ValueError, match="immutable"):
        accept_review(campaign, 0, root / "held.json", ["frames-000000-000004.jpg"])
    assert (
        PlayerPoseStore(tmp_path / "poses", store).read_clip(
            plan["clips"][0]["clip_id"]
        )
        is not None
    )
