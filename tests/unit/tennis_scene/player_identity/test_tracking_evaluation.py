"""Cross-clip precision with uncertain GT and track-axis checking."""

import pytest

from src.tennis_scene.player_identity.tracking_evaluation import compare_link_rows
from src.tennis_scene.player_identity_schema import PlayerIdentityRow


def _row(
    p: int, track_id: int, gid: str | None, status: str = "accepted"
) -> PlayerIdentityRow:
    return {
        "local_player_index": p,
        "player_track_id": track_id,
        "global_player_id": gid,
        "status": status,
        "reason": "fixture",
        "purity": "pure" if gid is not None else "unknown",
        "frame_intervals": [],
    }


def test_precision_scores_only_accepted_gt_and_uses_one_scope_permutation() -> None:
    gt = {
        "first": [_row(0, 2, "A"), _row(1, 4, "B")],
        "second": [_row(0, 8, "A"), _row(1, 9, None, "mixed_track")],
        "third": [_row(0, 1, "B"), _row(1, 2, "A")],
    }
    auto = {
        "first": [_row(0, 2, "Y"), _row(1, 4, "X")],
        "second": [_row(0, 8, None, "unresolved"), _row(1, 9, "X")],
        "third": [_row(0, 1, "Y"), _row(1, 2, "X")],
    }
    result = compare_link_rows(gt, auto)
    assert result["accepted_links_with_accepted_gt"] == 4
    assert result["accepted_gt_coverage"] == 0.8
    assert result["correct_accepted_links"] == 2
    assert result["gt_by_auto_status"]["mixed_track"]["accepted"] == 1
    assert (result["pair_tp"], result["pair_fp"], result["pair_fn"]) == (0, 2, 4)
    assert result["pair_precision"] == 0.0

    auto["third"].reverse()
    with pytest.raises(ValueError, match="P axes differ"):
        compare_link_rows(gt, auto)
