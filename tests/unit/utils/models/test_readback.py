"""Outputs reach the host in order while the device already runs the next batch."""

from collections.abc import Iterator
from contextlib import closing
from functools import partial

import pytest
import torch

from src.utils.models.readback import OutputReadbacks, Readback, decode_ahead


@pytest.mark.parametrize("fault", [None, "decode", "submit"])
def test_next_batch_is_submitted_before_the_previous_one_is_decoded(fault: str | None) -> None:
    events: list[tuple[str, int]] = []

    def decode(batch: int) -> int:
        events.append(("decode", batch))
        if fault == "decode" and batch == 0:
            raise ValueError("invalid output")
        return 10 * batch + 3

    def submitted() -> Iterator[Readback[int]]:
        for batch in range(3):
            if fault == "submit" and batch == 1:
                raise ValueError("invalid input")
            events.append(("submit", batch))
            yield Readback((), partial(decode, batch), model="fake",
                           release=partial(events.append, ("release", batch)))

    if fault is None:
        assert list(decode_ahead(submitted())) == [3, 13, 23]
        assert events == [
            ("submit", 0), ("submit", 1), ("decode", 0), ("release", 0),
            ("submit", 2), ("decode", 1), ("release", 1), ("decode", 2), ("release", 2),
        ]
        return
    with pytest.raises(ValueError, match="invalid"):
        list(decode_ahead(submitted()))
    # A failed run returns the buffers of every batch it had submitted.
    assert {batch for event, batch in events if event == "release"} == {
        batch for event, batch in events if event == "submit"}


def test_released_outputs_cannot_be_decoded() -> None:
    readbacks = OutputReadbacks(torch.device("cpu"), model="fake")
    pending = readbacks.submit((torch.arange(3),), torch.clone)
    with closing(pending):
        assert pending.decode().tolist() == [0, 1, 2]
    with pytest.raises(RuntimeError, match="already been released"):
        pending.decode()


@pytest.mark.cuda
def test_cuda_outputs_reuse_two_pinned_buffers_without_mixing_batches() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable for the pinned output copy")
    device = torch.device("cuda")
    readbacks = OutputReadbacks(device, model="fake")
    addresses = set()

    def decode(rows: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
        assert rows.is_pinned() and labels.is_pinned()
        addresses.add(rows.data_ptr())
        return rows.clone(), labels.tolist()

    sizes = (4, 4, 2, 4, 1)
    work = torch.randn((1500, 1500), device=device)
    batches = []

    def submitted() -> Iterator[Readback[tuple[torch.Tensor, list[int]]]]:
        for batch, size in enumerate(sizes):
            # Enough work that the copy must wait for the device.
            delay = (work @ work).sum() * 0
            rows = torch.full((size, 300, 6), float(batch), device=device) + delay
            batches.append(batch)
            yield readbacks.submit((rows, torch.arange(size, device=device) + 10 * batch), decode)

    results = list(decode_ahead(submitted()))
    for batch, (size, (rows, labels)) in enumerate(zip(sizes, results, strict=True)):
        assert rows.shape == (size, 300, 6) and bool((rows == batch).all())
        assert labels == [10 * batch + row for row in range(size)]
    assert len(addresses) == 2

    waiting = [readbacks.submit((torch.zeros(1, device=device),), torch.clone) for _ in range(2)]
    with pytest.raises(RuntimeError, match="two batches awaiting decoding"):
        readbacks.submit((torch.zeros(1, device=device),), torch.clone)
    for pending in waiting:
        pending.close()
