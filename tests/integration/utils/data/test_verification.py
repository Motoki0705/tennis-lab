from __future__ import annotations

import hashlib
import multiprocessing as mp
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from src.utils.checksum import dual_sha256
from src.utils.data.verification import SharedFileVerification


def _verify_worker(cache: SharedFileVerification, path: Path, gate: Any, counter: Any) -> None:
    def count_hash(p: Path) -> str:
        with counter.get_lock():
            counter.value += 1
        digest: str = dual_sha256(p)
        return digest

    assert gate.wait(120)
    with patch("src.utils.data.verification.dual_sha256", count_hash):
        for _ in range(3):
            cache.verify(path)


@pytest.mark.parametrize("method", ["fork", "spawn"])
def test_workers_share_successful_hash_once(tmp_path: Path, method: str) -> None:
    path = tmp_path / "source"
    path.write_bytes(b"verified content" * 1000)
    cache = SharedFileVerification({path: hashlib.sha256(path.read_bytes()).hexdigest()})
    ctx: Any = mp.get_context(method)
    gate, counter = ctx.Event(), ctx.Value("i", 0)
    # Bound production methods remain importable under pytest's importlib mode
    # when a spawned interpreter cannot import the tests namespace.
    workers = [ctx.Process(target=cache.verify, args=(path,)) if method == "spawn"
               else ctx.Process(target=_verify_worker, args=(cache, path, gate, counter)) for _ in range(3)]
    try:
        for worker in workers:
            worker.start()
        gate.set()
        for worker in workers:
            worker.join(120)
            assert worker.exitcode == 0
        if method == "fork":
            assert counter.value == 1
        with patch("src.utils.data.verification.dual_sha256", side_effect=AssertionError("rehash")):
            cache.verify(path)
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join(120)
