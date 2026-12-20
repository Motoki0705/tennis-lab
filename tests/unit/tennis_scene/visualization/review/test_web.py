"""Check the gallery identity before opening a listener."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from src.tennis_scene.visualization.review import web
from src.tennis_scene.visualization.review.gallery import Review
from src.utils.checksum import dual_sha256


@pytest.mark.parametrize("changed", ["Index", "Source"])
def test_changed_gallery_is_rejected_before_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    server = Mock(side_effect=AssertionError("unexpected server startup"))
    monkeypatch.setattr(web, "ThreadingHTTPServer", server)
    review = Mock(spec=Review)
    review.index_path = tmp_path / "scene.json"
    video = tmp_path / "cam.mp4"
    review.videos = {"cam": video}
    review.index_path.write_bytes(b"{}")
    video.write_bytes(b"synthetic")
    review.snapshot = {
        "index_sha256": dual_sha256(review.index_path),
        "sources": [{"camera_id": "cam", "available": True, "sha256": dual_sha256(video)}],
    }
    (review.index_path if changed == "Index" else video).write_bytes(b"changed")
    with pytest.raises(ValueError, match=f"{changed} changed after gallery capture"):
        web.make_server(review, port=0)
    server.assert_not_called()
