from __future__ import annotations

from pathlib import Path

import pytest

from src.synthetic_data_generation.visualization.publication.contracts import (
    PublicationManifest,
)
from tests.unit.synthetic_data_generation.visualization.publication.conftest import (
    valid_publication_bundle as valid_publication_bundle,
)


def test_manifest_rejects_unknown_top_level_keys(
    valid_publication_bundle: Path,
) -> None:
    import json

    payload = json.loads((valid_publication_bundle / "manifest.json").read_text())
    payload["foreign"] = True

    with pytest.raises(ValueError, match="keys differ"):
        PublicationManifest.from_dict(payload)
