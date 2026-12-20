from pathlib import Path

import pytest

from src.synthetic_data_generation.dataset.court import storage
from tests.support.synthetic_data_generation.dataset.court.storage_fixtures import (
    source_owner,
)


def test_in_place_and_unowned_staging_are_rejected(tmp_path: Path) -> None:
    source = source_owner(tmp_path)
    with pytest.raises(ValueError, match="disjoint"):
        storage.compact(source, source)
    destination = tmp_path / "result"
    destination.with_name(".result.compressing").mkdir()
    with pytest.raises(FileExistsError):
        storage.compact(source, destination)
