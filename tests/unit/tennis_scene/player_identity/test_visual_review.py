"""The independent reviewer receives a pinned, complete image inventory."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pytest

from src.tennis_scene.player_identity.meiji_tracking_inputs import (
    GROUND_TRUTH_SHA256,
    REGISTRY_IDS,
)
from src.tennis_scene.player_identity.visual_review import (
    BUNDLE_FILE,
    REVIEW_METHOD,
    VisualReviewInput,
    read_visual_review,
    require_blind_review_workspace,
)
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

TRACKING = "a" * 64
CLIP = "video_000/clip_013"


def _bundle(directory: Path) -> str:
    directory.mkdir()
    panel = directory / "panel.png"
    panel.write_bytes(b"pinned panel")
    manifest = directory / BUNDLE_FILE
    write_json_atomic(
        manifest,
        {
            "schema_version": 1,
            "method": REVIEW_METHOD,
            "source_gt_sha256": GROUND_TRUTH_SHA256,
            "tracking_sha256": TRACKING,
            "files": {"panel.png": dual_sha256(panel)},
            "requests": [
                {
                    "clip_id": CLIP,
                    "player_track_id": 5,
                    "start_frame": 2,
                    "end_frame": 5,
                    "reviewable_intervals": [[1, 5], [6, 7]],
                }
            ],
        },
    )
    return sha256(manifest.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("none", ""),
        ("edited_decision", "SHA-256 mismatch"),
        ("wrong_bundle", "do not match the pinned review bundle"),
        ("old_version", "do not match the pinned review bundle"),
        ("edited_panel", "file SHA-256 mismatch"),
        ("extra_file", "file inventory differs"),
        ("incomplete", "cover each requested frame"),
        ("unobserved_frame", "invalid or overlapping visual decision"),
    ],
)
def test_review_requires_fixed_inputs_and_complete_requested_frames(
    tmp_path: Path,
    fault: str,
    message: str,
) -> None:
    bundle = tmp_path / "bundle"
    pin = _bundle(bundle)
    path = tmp_path / "decisions.json"
    write_json_atomic(
        path,
        {
            "schema_version": 1 if fault == "old_version" else 2,
            "method": REVIEW_METHOD,
            "tracking_sha256": TRACKING,
            "bundle_sha256": "b" * 64 if fault == "wrong_bundle" else pin,
            "clips": {
                CLIP: [
                    {
                        "player_track_id": 5,
                        "start_frame": 1,
                        "end_frame": 3,
                        "global_player_id": "player_02",
                        "evidence": "panel.png cam0 and cam2 at frames 1 and 2 agree",
                    },
                    {
                        "player_track_id": 5,
                        "start_frame": 3,
                        "end_frame": {"incomplete": 4, "unobserved_frame": 6}.get(
                            fault, 5
                        ),
                        "global_player_id": None,
                        "evidence": "panel.png views conflict after frame 2",
                    },
                ]
            },
        },
    )
    review = VisualReviewInput(path, dual_sha256(path), bundle, pin)
    if fault == "edited_decision":
        path.write_bytes(path.read_bytes() + b"\n")
    if fault == "edited_panel":
        (bundle / "panel.png").write_bytes(b"altered panel")
    if fault == "extra_file":
        (bundle / "extra.json").write_bytes(b"{}")
    if fault != "none":
        with pytest.raises(ValueError, match=message):
            read_visual_review(
                review, tracking_sha256=TRACKING, registry_ids=REGISTRY_IDS
            )
    else:
        result = read_visual_review(
            review, tracking_sha256=TRACKING, registry_ids=REGISTRY_IDS
        )
        assert [
            (row.start_frame, row.end_frame, row.global_player_id)
            for row in result[CLIP]
        ] == [
            (1, 3, "player_02"),
            (3, 5, None),
        ]


@pytest.mark.parametrize(
    "filename", ["auto_link_inputs.json", "identity_comparison.json"]
)
def test_review_workspace_rejects_machine_outputs_even_in_nested_directories(
    tmp_path: Path,
    filename: str,
) -> None:
    nested = tmp_path / "another_output" / "nested"
    nested.mkdir(parents=True)
    require_blind_review_workspace(tmp_path)
    (nested / filename).write_bytes(b"{}")
    with pytest.raises(
        ValueError, match="Remove automatic-link and comparison outputs"
    ):
        require_blind_review_workspace(tmp_path)
