from __future__ import annotations

from pathlib import Path

from src.synthetic_data_generation.visualization.publication.contracts import (
    PUBLICATION_COORDINATE_CONTRACT,
    PublicationManifest,
)
from tests.unit.synthetic_data_generation.visualization.publication.conftest import (
    valid_publication_bundle as valid_publication_bundle,
)


def test_manifest_round_trip_preserves_exact_schema(
    valid_publication_bundle: Path,
) -> None:
    import json

    payload = json.loads((valid_publication_bundle / "manifest.json").read_text())
    manifest = PublicationManifest.from_dict(payload)

    assert manifest.to_dict() == payload
    assert set(payload) == {
        "schema",
        "bundle_schema",
        "request_schema",
        "scene_id",
        "resolved_config",
        "source_owners",
        "artifacts",
        "coordinate_contract",
        "diagnostic_versions",
        "metrics",
        "asset_policy",
    }
    assert manifest.coordinate_contract == PUBLICATION_COORDINATE_CONTRACT
