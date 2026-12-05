from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pytest

from src.tennis_scene.analytics.visual_labels import read_visual_labels


def test_visual_label_csv_preserves_source_bytes_and_unknown_hitter(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    header = (
        b"clip_id,source_event_id,frame,subtype,split,gt_local_player_id,"
        b"gt_local_player_index,visibility_status,audit_note\r\n"
    )
    observed = b'video/clip,e1,24,smash,test,41,0,confirmed,"cam1, clear view"\r\n'
    unknown = b"video/clip,e2,27,smash,test,,,unidentifiable,occlusion\r\n"
    path.write_bytes(header + observed + unknown)

    labels, digest = read_visual_labels(path, {"video/clip": "test"})
    assert digest == sha256(header + observed + unknown).hexdigest()
    first, second = labels["video/clip", "e1"], labels["video/clip", "e2"]
    assert (first.frame, first.gt_local_player_id, first.gt_local_player_index) == (24, 41, 0)
    assert first.audit_note == "cam1, clear view"
    assert (second.gt_local_player_id, second.gt_local_player_index) == (None, None)

    path.write_bytes(header + observed + unknown + observed)
    with pytest.raises(ValueError, match="Invalid or duplicate ground truth"):
        read_visual_labels(path, {"video/clip": "test"})
