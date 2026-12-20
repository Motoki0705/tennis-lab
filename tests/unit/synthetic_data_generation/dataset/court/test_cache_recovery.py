"""Small in-memory remote and real archive bytes for durable court caches."""

import json
from unittest.mock import Mock

import pytest

from src.synthetic_data_generation.dataset.court.scale.durability import _restore_cache
from src.synthetic_data_generation.dataset.court.scale.durable_storage import (
    BundleStore,
)


@pytest.fixture
def cache(tmp_path):
    objects: dict[str, bytes] = {}
    remote = Mock()
    remote.exists.side_effect = objects.__contains__
    remote.get.side_effect = lambda name, local: local.write_bytes(objects[name])
    remote.put.side_effect = lambda path, name: objects.__setitem__(
        name, path.read_bytes()
    )
    source = tmp_path / "source"
    store = BundleStore(source, remote)
    names = ["stores/key/a", "stores/key/b"]
    (source / "stores/key").mkdir(parents=True)
    for name in names:
        (source / name).write_bytes(b"bundle")
    receipt = store.publish(
        "receipts/caches/key.json",
        names,
        identity={"kind": "cache", "cache_key": "key", "request_sha256": "owner"},
    )
    return BundleStore(tmp_path / "target", remote), objects, receipt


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
