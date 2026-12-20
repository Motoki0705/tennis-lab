from unittest.mock import Mock

import pytest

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
