"""Publishing reviewed JPEGs must preserve the exact archive and byte ranges."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.tasks.ball_detection.generate_dataset.publishing import adopted


def test_jpeg_publication_links_original_ranges_and_refuses_changed_archive(
    tmp_path, monkeypatch
):
    frames = (
        SimpleNamespace(offset=0, length=13),
        SimpleNamespace(offset=13, length=7),
    )
    manifest = SimpleNamespace(
        jpeg=SimpleNamespace(frames=frames), media=SimpleNamespace(digest="a" * 64)
    )
    clip = adopted.PublicationClip(
        manifest, "source", Mock(), (Mock(), Mock()), tmp_path / "frames"
    )
    monkeypatch.setattr(adopted, "check_clip", lambda *_: None)
    writer = Mock()
    writer.link_clip.return_value = manifest.media.digest
    clip.write(writer)
    writer.encode_clip.assert_not_called()
    writer.link_clip.assert_called_once()
    _, _, path, offsets, lengths = writer.link_clip.call_args.args
    assert path == clip.path
    assert offsets.tolist() == [0, 13]
    assert lengths.tolist() == [13, 7]

    writer.link_clip.return_value = "b" * 64
    with pytest.raises(ValueError, match="archive changed"):
        clip.write(writer)
