"""Bring model outputs to the host while the device computes the next batch."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from typing import Generic, TypeVar

import torch

from src.utils.inference_recording import span

ResultT = TypeVar("ResultT")


class Readback(Generic[ResultT]):
    """The outputs of one forward, held until the host has decoded them.

    ``decode`` receives buffers that a later batch reuses, so its result must
    not share memory with them.
    """

    def __init__(
        self,
        outputs: tuple[torch.Tensor, ...],
        decode: Callable[..., ResultT],
        *,
        model: str,
        ready: torch.cuda.Event | None = None,
        release: Callable[[], None] | None = None,
    ) -> None:
        self._outputs: tuple[torch.Tensor, ...] | None = outputs
        self._decode, self._model = decode, model
        self._ready, self._release = ready, release

    def wait(self) -> None:
        """Block until the outputs have arrived, keeping them readable."""
        if self._ready is not None:
            with span("cuda_sync", model=self._model, operation="output_ready"):
                self._ready.synchronize()
            self._ready = None

    def decode(self) -> ResultT:
        if self._outputs is None:
            raise RuntimeError(f"{self._model} outputs have already been released")
        self.wait()
        with torch.no_grad(), span(
            "postprocess", model=self._model, operation="decode_output"
        ):
            return self._decode(*self._outputs)

    def close(self) -> None:
        release, self._release = self._release, None
        try:
            self.wait()
        finally:
            self._outputs = None
        if release is not None:
            release()


class OutputReadbacks:
    """Copy the outputs of each batch on a CUDA stream of their own.

    Two batches can await decoding: one whose outputs the host is reading, and
    one the device is still computing. Their pinned buffers are reused.
    """

    def __init__(self, device: torch.device, *, model: str) -> None:
        self.device, self.model = device, model
        self._stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self._buffers: list[tuple[torch.Tensor, ...]] = [(), ()]

    def submit(
        self, outputs: tuple[torch.Tensor, ...], decode: Callable[..., ResultT]
    ) -> Readback[ResultT]:
        """Enqueue the copy of batch-first ``outputs``; decode in the same order."""
        with span(
            "transfer",
            model=self.model,
            operation="output_to_host",
            device=str(self.device),
        ):
            if self._stream is None:
                hosts = tuple(output.cpu() for output in outputs)
                return Readback(hosts, decode, model=self.model)
            return self._copy(outputs, decode, self._stream)

    def _copy(
        self,
        outputs: tuple[torch.Tensor, ...],
        decode: Callable[..., ResultT],
        stream: torch.cuda.Stream,
    ) -> Readback[ResultT]:
        if not self._buffers:
            raise RuntimeError(f"{self.model} already has two batches awaiting decoding")
        buffers = self._buffers.pop()
        try:
            if not _fit(buffers, outputs):
                buffers = ()
                buffers = tuple(
                    torch.empty(output.shape, dtype=output.dtype, pin_memory=True)
                    for output in outputs
                )
            hosts = tuple(
                buffer[: len(output)]
                for buffer, output in zip(buffers, outputs, strict=True)
            )
            compute = torch.cuda.current_stream(self.device)
            ready = torch.cuda.Event()
            with torch.cuda.stream(stream):
                stream.wait_stream(compute)
                for host, output in zip(hosts, outputs, strict=True):
                    host.copy_(output, non_blocking=True)
                    output.record_stream(stream)
                ready.record(stream)
        except BaseException:
            stream.synchronize()
            self._buffers.append(buffers)
            raise
        return Readback(
            hosts,
            decode,
            model=self.model,
            ready=ready,
            release=lambda: self._buffers.append(buffers),
        )


def _fit(buffers: tuple[torch.Tensor, ...], outputs: tuple[torch.Tensor, ...]) -> bool:
    return len(buffers) == len(outputs) and all(
        buffer.dtype == output.dtype
        and buffer.shape[1:] == output.shape[1:]
        and len(buffer) >= len(output)
        for buffer, output in zip(buffers, outputs, strict=True)
    )


def decode_ahead(submitted: Iterable[Readback[ResultT]]) -> Iterator[ResultT]:
    """Decode batches in order, submitting each before its predecessor is decoded."""
    pending: Readback[ResultT] | None = None
    try:
        for current in submitted:
            previous, pending = pending, current
            if previous is not None:
                with closing(previous):
                    result = previous.decode()
                yield result
        if pending is not None:
            yield pending.decode()
    finally:
        if pending is not None:
            pending.close()
