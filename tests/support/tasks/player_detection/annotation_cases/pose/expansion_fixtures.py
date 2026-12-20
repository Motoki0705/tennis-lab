from pathlib import Path

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.player_detection.annotation.pose.dataset import (
    save_approved,
    update_entry,
)
from src.tasks.player_detection.annotation.pose.reader import PlayerPoseStore
from src.tasks.player_detection.annotation.pose.reviews import validate_and_remap
from src.tasks.player_detection.annotation.pose.selection import (
    initialize,
)
from src.tasks.player_detection.annotation.pose.storage import (
    clip_root,
    digest,
    write_json,
    write_npz,
)
from tests.support.tasks.player_detection.pose_campaign import raw_tracks
from tests.support.tasks.player_detection.pose_campaign import store as store
from tests.unit.tasks.player_detection.annotation.pose.test_campaign import (
    decision,
    segment,
)


def prior_fixture(
    store: BallDataset, tmp_path: Path, corrected: dict | None = None
) -> Path:
    source = tmp_path / "prior-poses"
    campaign = tmp_path / "prior-campaign"
    initialize(
        campaign,
        {
            "image_root": str(tmp_path / "data/ball_detection/web"),
            "source": "web",
            "dataset": str(source),
            "project_root": str(tmp_path),
            "presence_threshold": 0.4,
            "assets": {},
        },
    )
    root = clip_root(campaign, 0)
    raw = raw_tracks()
    write_npz(root / "tracks.npz", **raw)
    write_json(
        root / "input.json",
        {
            "corrected_input": corrected,
            "clip_id": store.clips[0].clip_id,
            "shard_sha256": store.read_clip(store.clips[0].clip_id).shard_sha256,
        },
    )
    write_json(
        root / "generation.json",
        {
            "status": "complete",
            "corrected_input": corrected,
            "raw_tracks": 2,
            "frame_count": 4,
            "clip_id": store.clips[0].clip_id,
            "files": {
                name: digest(root / name) for name in ("tracks.npz", "input.json")
            },
        },
    )
    review = decision([segment(3, 0, 2, "player_1"), segment(8, 2, 4, "player_1")])
    review.update(
        reviewed_sheets=["frames-000000-000004.jpg"],
        clip_id=store.clips[0].clip_id,
        raw_tracks_sha256=digest(root / "tracks.npz"),
    )
    arrays = validate_and_remap(
        raw,
        review,
        clip_id=store.clips[0].clip_id,
        raw_hash=review["raw_tracks_sha256"],
        required_sheets=review["reviewed_sheets"],
    )
    (root / "evidence").mkdir()
    (root / "evidence/frames-000000-000004.jpg").write_bytes(b"visual evidence")
    write_npz(source / "clips/approved.npz", **arrays)
    write_json(source / "reviews/approved.json", review)
    update_entry(
        source,
        0,
        **save_approved(
            PlayerPoseStore(source, store),
            0,
            store.read_clip(store.clips[0].clip_id),
            root,
            "keypoints",
            source / "clips/approved.npz",
            source / "reviews/approved.json",
            {
                name: digest(root / "evidence" / name)
                for name in review["reviewed_sheets"]
            },
        ),
    )
    return source
