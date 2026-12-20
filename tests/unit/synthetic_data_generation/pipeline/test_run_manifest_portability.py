"""Portable source-authority checks for canonical scene manifests."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.synthetic_data_generation.pipeline.run_manifest import MutableRunManifest
from tests.support.synthetic_data_generation.pipeline.run_manifest_portability_fixtures import (
    _request,
)

pytestmark = pytest.mark.unit


def test_matching_manifest_path_does_not_require_ingested_copy(
    tmp_path: Path,
) -> None:
    requested = tmp_path / "source.mp4"
    requested.write_bytes(b"video")
    request = _request(requested)
    manifest = MutableRunManifest.create(request)

    manifest.assert_request_compatible(
        request,
        canonical_source_video=tmp_path / "missing.mp4",
    )
