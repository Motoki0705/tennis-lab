from pathlib import Path

import pytest

from src.tasks.annotation.prepared.contracts import ClipManifest
from src.tasks.annotation.prepared.layout import (
    done_video_path,
    published_video_path,
    video_path,
)
from tests.unit.tasks.annotation.prepared.conftest import manifest as manifest


def test_published_video_rejects_ambiguous_and_linked_inputs(
    tmp_path: Path, manifest: ClipManifest
) -> None:
    pending = video_path(tmp_path, manifest)
    done = done_video_path(tmp_path, manifest)
    for path in (pending, done):
        path.parent.mkdir(parents=True)
        path.touch()
    with pytest.raises(ValueError, match="both videos and done"):
        published_video_path(tmp_path, manifest)
    pending.unlink()
    assert published_video_path(tmp_path, manifest) == done
    pending.symlink_to(done)
    with pytest.raises(ValueError, match="symlinks"):
        published_video_path(tmp_path, manifest)
