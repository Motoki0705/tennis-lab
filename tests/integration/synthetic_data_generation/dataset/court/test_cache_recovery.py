from unittest.mock import Mock

import pytest

from src.synthetic_data_generation.dataset.court.scale.durability import _restore_cache
from tests.support.synthetic_data_generation.dataset.court.cache_recovery_fixtures import (
    cache as cache,
)


def test_conflict_in_last_file_preserves_local_bytes_and_prevents_partial_restore(
    cache,
):
    store, _, _ = cache
    conflict = store.root / "stores/key/b"
    conflict.parent.mkdir(parents=True)
    conflict.write_bytes(b"local")
    with pytest.raises(ValueError, match="conflict"):
        _restore_cache(store, "key", "owner")
    assert conflict.read_bytes() == b"local"
    assert not (store.root / "stores/key/a").exists()


def test_unfinished_staging_is_preserved_until_explicit_retry(tmp_path):
    import hashlib

    from src.synthetic_data_generation.dataset.court.scale.durability import (
        DurableGeneration,
    )
    from src.synthetic_data_generation.dataset.court.scale.publication import (
        RenderCacheContext,
    )

    request = tmp_path / "requests" / (hashlib.sha256(b"{}").hexdigest() + ".json")
    request.parent.mkdir()
    request.write_bytes(b"{}")
    partial = tmp_path / ".staging/key/frame"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"partial")
    telemetry = Mock()
    generation = DurableGeneration(tmp_path, request, Mock(), telemetry)
    with pytest.raises(RuntimeError, match="retry-staging"):
        generation.prepare(RenderCacheContext("key", "scene", "trajectory", 0, 0))
    assert partial.read_bytes() == b"partial"
    assert not (tmp_path / "failed-attempts").exists()
    telemetry.begin.assert_not_called()
