"""Small in-memory remote and real archive bytes for durable court caches."""

import json

import pytest

from src.synthetic_data_generation.dataset.court.scale.durability import _restore_cache
from tests.support.synthetic_data_generation.dataset.court.cache_recovery_fixtures import (
    cache as cache,
)


@pytest.mark.parametrize(
    "issue,reason",
    [
        ("missing", "no acknowledged cache"),
        ("foreign", "identity"),
        ("corrupt", "hash mismatch"),
    ],
)
def test_cache_requires_acknowledgement_owner_and_verified_bytes(cache, issue, reason):
    store, objects, receipt = cache
    if issue == "missing":
        del objects["receipts/caches/key.json"]
    elif issue == "foreign":
        objects["receipts/caches/key.json"] = json.dumps(
            {**receipt, "request_sha256": "other"}
        ).encode()
    else:
        archive = receipt["archive_path"]
        objects[archive] = b"!" + objects[archive][1:]
    with pytest.raises(ValueError, match=reason):
        _restore_cache(store, "key", "owner")
    assert not (store.root / "stores").exists()
