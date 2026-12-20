from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest

from src.utils.data.verification import SharedFileVerification


def test_upfront_pool_publishes_to_parent_and_future_workers(tmp_path: Path) -> None:
    files = {}
    for i in range(3):
        path = tmp_path / str(i)
        path.write_bytes(str(i).encode())
        files[path] = hashlib.sha256(path.read_bytes()).hexdigest()
    cache = SharedFileVerification(files)
    cache.verify_all(2)
    with patch("src.utils.data.verification.dual_sha256", side_effect=AssertionError("rehash")):
        for path in files:
            cache.verify(path)


def test_pool_propagates_failure_without_trusting_the_bad_file(tmp_path: Path) -> None:
    path = tmp_path / "source"
    path.write_bytes(b"wrong")
    cache = SharedFileVerification({path: hashlib.sha256(b"correct").hexdigest()})
    with pytest.raises(ValueError, match="checksum"):
        cache.verify_all(2)
    with pytest.raises(ValueError, match="checksum"):
        cache.verify(path)
