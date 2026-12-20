from __future__ import annotations

from pathlib import Path

import pytest

from src.synthetic_data_generation.pipeline.run_manifest import MutableRunManifest
from tests.support.synthetic_data_generation.pipeline.run_manifest_portability_fixtures import (
    _request,
)


def test_relocated_source_is_accepted_when_ingested_copy_is_identical(
    tmp_path: Path,
) -> None:
    requested = tmp_path / "mounted" / "source.mp4"
    requested.parent.mkdir()
    requested.write_bytes(b"same-video-bytes")
    canonical = tmp_path / "scene" / "source" / "video.mp4"
    canonical.parent.mkdir(parents=True)
    canonical.write_bytes(requested.read_bytes())
    request = _request(requested)
    manifest = MutableRunManifest.create(request)
    manifest.source_video = "/old-host/project/data/source.mp4"

    manifest.assert_request_compatible(
        request,
        canonical_source_video=canonical,
    )


def test_relocated_source_is_rejected_when_ingested_copy_differs(
    tmp_path: Path,
) -> None:
    requested = tmp_path / "mounted" / "source.mp4"
    requested.parent.mkdir()
    requested.write_bytes(b"requested-video")
    canonical = tmp_path / "scene" / "source" / "video.mp4"
    canonical.parent.mkdir(parents=True)
    canonical.write_bytes(b"different-video")
    request = _request(requested)
    manifest = MutableRunManifest.create(request)
    manifest.source_video = "/old-host/project/data/source.mp4"

    with pytest.raises(ValueError, match="source video disagrees"):
        manifest.assert_request_compatible(
            request,
            canonical_source_video=canonical,
        )
