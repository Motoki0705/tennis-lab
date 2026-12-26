"""The seeded reading order, the ring buffer and the host memory limit."""

import itertools
import threading

import numpy as np
import pytest
import torch

from src.tasks.ball_detection.vjepa.mixing import (
    MixingBuffer,
    Pairs,
    chunk_order,
    draw,
    plan_chunks,
    read_ahead,
    require_host_memory,
)
from src.tasks.ball_detection.vjepa.targets import PairTargets


def target(steps: list[int], length: int) -> PairTargets:
    valid = torch.zeros(length, 2, dtype=torch.bool)
    valid[steps, 1] = True
    return PairTargets(torch.zeros(length, 2, 2), valid, len(steps), 0)


def pairs(chunk) -> Pairs:
    """Features and points that name their view and time step."""
    values = torch.from_numpy(chunk.view * 100 + chunk.pairs).float()
    return Pairs(values.to(torch.bfloat16)[:, None, None, None], values[:, None, None].expand(-1, 2, 2),
                 torch.ones(len(values), 2, dtype=torch.bool))


PLAN = plan_chunks([target([0, 1, 3, 17, 18], 40), target([], 40), target(list(range(20, 40)), 40)], 16)


def test_chunks_stay_inside_sixteen_steps_and_skip_steps_without_a_teacher():
    assert [(chunk.view, chunk.pairs.tolist()) for chunk in PLAN] == [
        (0, [0, 1, 3]), (0, [17, 18]), (2, list(range(20, 32))), (2, list(range(32, 40)))
    ]


def test_every_pass_reads_all_chunks_in_a_new_seeded_order():
    def order(seed: int) -> list[tuple[int, int]]:
        return [(c.view, int(c.pairs[0])) for c in itertools.islice(chunk_order(PLAN, seed), 24)]

    passes = [order(42)[i:i + 4] for i in range(0, 24, 4)]
    assert all(sorted(p) == [(0, 0), (0, 17), (2, 20), (2, 32)] for p in passes)
    assert len({tuple(p) for p in passes}) > 1
    assert order(42) == order(42) != order(43)


def batches(seed: int, depth: int, *, slow: bool) -> list[list[float]]:
    """Eight updates. A slow disk starts a read only after the consumer asks for it."""
    demand = threading.Semaphore(0)

    def load(chunk):
        if slow:
            assert demand.acquire(timeout=30)
        return pairs(chunk)

    reads = read_ahead(load, chunk_order(PLAN, seed), depth)
    buffer, result = MixingBuffer(20, (1, 1, 1)), []

    def read() -> Pairs:
        demand.release()
        loaded: Pairs = next(reads)
        return loaded

    try:
        while not buffer.full:
            buffer.insert(read())
        for update in range(8):
            buffer.insert(read())
            batch = buffer.take(draw(seed, update, buffer=20, batch=6), features=torch.empty(6, 1, 1, 1, dtype=torch.bfloat16))
            assert torch.equal(batch.features.flatten().float(), batch.uv[:, 0, 0])
            result.append(batch.uv[:, 0, 0].tolist())
    finally:
        demand.release(depth)  # let the reads that nobody will consume finish
        reads.close()
    return result


def test_batches_depend_on_the_seed_and_not_on_the_speed_of_the_reads():
    expected = batches(42, 1, slow=False)
    assert batches(42, 4, slow=False) == expected
    assert batches(42, 4, slow=True) == expected
    assert batches(43, 1, slow=False) != expected


def test_a_failed_read_stops_the_consumer():
    def load(item: int) -> int:
        if item == 2:
            raise OSError("disk")
        return item

    reads = read_ahead(load, range(5), 2)
    assert [next(reads), next(reads)] == [0, 1]
    with pytest.raises(OSError, match="disk"):
        next(reads)


def test_new_pairs_replace_the_oldest():
    buffer = MixingBuffer(4, (1, 1, 1))
    for start in (0, 3):
        chunk = type(PLAN[0])(0, np.arange(start, start + 3))
        with pytest.raises(ValueError, match="Fill"):
            buffer.take(torch.arange(4), features=torch.empty(4, 1, 1, 1, dtype=torch.bfloat16))
        buffer.insert(pairs(chunk))
    batch = buffer.take(torch.arange(4), features=torch.empty(4, 1, 1, 1, dtype=torch.bfloat16))
    assert batch.features.flatten().tolist() == [4, 5, 2, 3]
    assert len(set(draw(42, 0, buffer=4, batch=4).tolist())) == 4


def test_the_recipe_needs_21_gb_and_stops_when_they_are_missing():
    # 3,072 buffered, 48 in flight and 64 batched pairs of 4.47 MB, plus 6 GiB.
    need = dict(pairs=3072 + 48 + 64, pair_bytes=28 * 48 * 1664 * 2, reserve_bytes=6 * 2**30)
    assert require_host_memory(**need, available=21 * 10**9)["required_bytes"] == 20_683_948_032
    with pytest.raises(MemoryError, match="--buffer-pairs"):
        require_host_memory(**need, available=20 * 10**9)
