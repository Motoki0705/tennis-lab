from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.player_association.appearance.encoders import (
    CLIP_REID_NORMALIZATION_VERSION,
)
from src.tasks.player_detection.annotation.pose.generation import (
    _cached_chunk,
    _save_chunk,
)
from src.tasks.player_detection.annotation.pose.reviews import (
    validate_and_remap,
)
from src.tasks.player_detection.annotation.pose.selection import (
    initialize,
    presence_counts,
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
from tests.support.tasks.player_detection.pose_images import web_images
from tests.unit.tasks.ball_detection.data.datasets.test_dataset import (
    meiji_4cam_root as meiji_4cam_root,
)


def segment(
    track: int, start: int, stop: int, player: str | None, role: str = "player"
) -> dict:
    return {
        "raw_track_id": track,
        "start_frame": start,
        "stop_frame": stop,
        "role": role,
        "player_id": player,
        "evidence_frames": [start],
        "reason": "Same clothing and continuous motion in viewed frames",
    }


def decision(segments: list[dict]) -> dict:
    return {
        "clip_id": "clip",
        "raw_tracks_sha256": "hash",
        "status": "approved",
        "reviewed_sheets": ["frames.jpg"],
        "segments": segments,
        "notes": "",
    }


def remap(raw: dict, review: dict) -> dict:
    result: dict = validate_and_remap(
        raw, review, clip_id="clip", raw_hash="hash", required_sheets=["frames.jpg"]
    )
    return result


def test_fragment_merge_reuses_pose_and_keeps_missing_frames() -> None:
    raw = raw_tracks()
    raw["detection_rows"][1, 2] = -1
    output = remap(
        raw, decision([segment(3, 0, 2, "player_1"), segment(8, 3, 4, "player_1")])
    )
    assert output["player_ids"].tolist() == ["player_1"]
    assert output["observed"][:, 0].tolist() == [True, True, False, True]
    assert output["raw_track_ids"][:, 0].tolist() == [3, 3, -1, 8]
    assert (output["keypoints"][2] == 0).all()
    assert (output["keypoints"][3, 0] == 2).all()


def test_id_switch_splits_one_track_and_excludes_non_player() -> None:
    raw = raw_tracks()
    raw["detection_rows"][0] = [0, 1, 4, 5]
    output = remap(
        raw,
        decision(
            [
                segment(3, 0, 2, "player_1"),
                segment(3, 2, 4, "player_2"),
                segment(8, 2, 4, None, "non_player"),
            ]
        ),
    )
    assert output["observed"].tolist() == [
        [True, False],
        [True, False],
        [False, True],
        [False, True],
    ]
    assert output["detection_rows"][:, 1].tolist() == [-1, -1, 4, 5]


def test_same_frame_identity_collision_requires_explicit_duplicate() -> None:
    raw = raw_tracks()
    raw["detection_rows"][0] = [0, 1, 4, 5]
    with pytest.raises(ValueError, match="Two raw tracks"):
        remap(
            raw, decision([segment(3, 0, 4, "player_1"), segment(8, 2, 4, "player_1")])
        )
    output = remap(
        raw,
        decision(
            [segment(3, 0, 4, "player_1"), segment(8, 2, 4, "player_1", "duplicate")]
        ),
    )
    assert (output["keypoints"][:, 0] == 1).all()
    with pytest.raises(ValueError, match="duplicate needs"):
        remap(
            raw_tracks(),
            decision(
                [
                    segment(3, 0, 2, "player_1"),
                    segment(8, 2, 4, "player_1", "duplicate"),
                ]
            ),
        )


@pytest.mark.parametrize(
    "change, message",
    [
        ("omit", "exactly one"),
        ("overlap", "overlapping"),
        ("wrong_hash", "identity"),
        ("unknown", "unresolved"),
        ("unseen_sheet", "All frame"),
        ("invent_track", "Invalid track"),
    ],
)
def test_incomplete_or_invented_reviews_are_rejected(change: str, message: str) -> None:
    review = decision([segment(3, 0, 2, "player_1"), segment(8, 2, 4, "player_1")])
    if change == "omit":
        review["segments"].pop()
    elif change == "overlap":
        review["segments"].append(segment(3, 0, 1, "player_1"))
    elif change == "wrong_hash":
        review["raw_tracks_sha256"] = "other"
    elif change == "unknown":
        review["segments"][0].update(role="unknown", player_id=None)
    elif change == "unseen_sheet":
        review["reviewed_sheets"] = []
    else:
        review["segments"][0]["raw_track_id"] = 99
    with pytest.raises(ValueError, match=message):
        remap(raw_tracks(), review)


def test_presence_protects_unknowns_excludes_context_and_respects_boundary(
    store: BallDataset,
    tmp_path: Path,
) -> None:
    result = presence_counts(store, 0.4)[0]
    assert result["presence_rate"] == 0.75 and result["selected"]
    assert result["unresolved_frames"] == 1
    assert not presence_counts(store, 0.75)[0]["selected"]
    context = web_images(tmp_path / "context", ("one",), context=True)
    assert presence_counts(context, 0.4)[0]["presence_rate"] == 2 / 3
    incomplete = web_images(tmp_path / "unreviewed", ("one",), unreviewed=True)
    assert (
        presence_counts(incomplete, 1.0)[0]["reason"]
        == "unreviewed_target_frames_retained"
    )


def test_unreviewed_meiji_keeps_offscreen_predictions_out_of_presence(
    meiji_4cam_root: Path,
) -> None:
    from src.tasks.player_detection.annotation.pose.orchestrator import orchestrate

    root = meiji_4cam_root.parent
    campaign = root / "campaign"
    plan = initialize(
        campaign,
        dict(
            source="meiji",
            image_root=str(meiji_4cam_root),
            dataset=str(root / "poses"),
            project_root=str(root),
            presence_threshold=1.0,
            assets={},
        ),
    )
    entries = plan["clips"]
    assert len(entries) == 4
    with pytest.raises(ValueError, match="support reuse only"):
        orchestrate(campaign)
    for row in entries:
        assert row["target_frames"] == 2 and row["reviewed_target_frames"] == 0
        assert row["presence_rate"] is None and row["present_frames"] == 0
        assert row["selected"] and row["reason"] == "unreviewed_target_frames_retained"


def test_committed_chunk_corruption_is_not_silently_reused(tmp_path: Path) -> None:
    path = tmp_path / "features.npz"
    _save_chunk(path, value=np.arange(3))
    assert _cached_chunk(path)
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Artifact changed"):
        _cached_chunk(path)


def test_queue_resume_does_not_duplicate_an_owned_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.player_detection.annotation.pose import orchestrator

    campaign = tmp_path / "campaign"
    campaign.mkdir()
    root = clip_root(campaign, 7)
    write_json(root / "queue-attempt-00.json", {"job": "owned.job"})
    config = {"queue_dir": str(tmp_path / "queue"), "generation_attempts": 2}
    plan = {
        "clips": [{"selected": True, "index": 7, "clip_id": "clip", "frame_count": 4}]
    }
    monkeypatch.setattr(orchestrator, "load_campaign", lambda _: (config, plan, None))
    monkeypatch.setattr(
        orchestrator,
        "enqueue_clip",
        lambda *_: pytest.fail("existing job must be resumed"),
    )

    def finished(queue: Path, name: str) -> str:
        assert name == "owned.job"
        artifact = root / "tracks.npz"
        write_npz(artifact, test=np.arange(2))
        write_json(
            root / "generation.json",
            {
                "clip_reid_normalization": CLIP_REID_NORMALIZATION_VERSION,
                "files": {"tracks.npz": digest(artifact)},
            },
        )
        return "done"

    monkeypatch.setattr(orchestrator, "queue_state", finished)
    orchestrator.generate_through_queue(campaign)
    assert read_json(campaign / "generation_status.json")["status"] == "complete"
    stale = {"files": {"tracks.npz": digest(root / "tracks.npz")}}
    write_json(root / "generation.json", stale)
    with pytest.raises(
        ValueError, match="start a new campaign with the pinned corrected bbox input"
    ):
        orchestrator.generate_through_queue(campaign)
    assert read_json(root / "generation.json") == stale


def test_queue_stops_after_three_clip_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.player_detection.annotation.pose import orchestrator

    campaign = tmp_path / "campaign"
    campaign.mkdir()
    config = {"queue_dir": str(tmp_path / "queue"), "generation_attempts": 2}
    plan = {
        "clips": [
            {"selected": True, "index": i, "clip_id": str(i), "frame_count": 4}
            for i in range(4)
        ]
    }
    calls = []
    monkeypatch.setattr(orchestrator, "load_campaign", lambda _: (config, plan, None))

    def enqueue(_: dict, __: Path, index: int, attempt: int) -> str:
        calls.append((index, attempt))
        return f"owned-{index}-{attempt}.job"

    monkeypatch.setattr(orchestrator, "enqueue_clip", enqueue)
    monkeypatch.setattr(orchestrator, "queue_state", lambda *_: "failed")
    monkeypatch.setattr(orchestrator.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="Three consecutive"):
        orchestrator.generate_through_queue(campaign)
    assert calls == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
