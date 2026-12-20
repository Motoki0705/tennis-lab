"""Runtime boundaries for the CPU Unit command only."""

from __future__ import annotations

import os
import socket
import subprocess
from collections.abc import Iterator, Mapping
from functools import wraps
from multiprocessing.process import BaseProcess
from typing import Any
from weakref import WeakValueDictionary

import pytest


@pytest.fixture(scope="session", autouse=True)  # type: ignore[untyped-decorator]
def cpu_unit_boundaries() -> Iterator[None]:
    # Install after collection, inside each executing worker. In particular,
    # xdist itself needs to start processes before the suite begins.
    import av
    import torch
    from pytorch_lightning import LightningModule, Trainer
    from starlette.testclient import TestClient
    from torch.optim import Optimizer
    from torch.optim.lr_scheduler import LRScheduler

    def forbid(target: object, name: str, operation: str) -> None:
        def rejected(*args: object, **kwargs: object) -> None:
            pytest.fail(
                f"CPU Unit cannot execute {operation}. "
                "Isolate the local decision or use Integration/E2E.",
                pytrace=False,
            )

        patch.setattr(target, name, rejected)

    # Compare tensor identity, not test names, filenames or model classes.
    # Unit tests can still compare two implementations with in-memory weights.
    # Weak references do not keep checkpoint storage alive between tests.
    loaded: WeakValueDictionary[int, torch.Tensor] = WeakValueDictionary()
    load = torch.load
    restore = torch.nn.Module.load_state_dict

    @wraps(load)
    def read_weights(*args: Any, **kwargs: Any) -> Any:
        result = load(*args, **kwargs)
        if isinstance(result, Mapping):
            for weights in (result, result.get("state_dict"), result.get("model")):
                if isinstance(weights, Mapping):
                    for tensor in weights.values():
                        if isinstance(tensor, torch.Tensor):
                            loaded[id(tensor)] = tensor
        return result

    @wraps(restore)
    def restore_weights(self: Any, state_dict: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(state_dict, Mapping) and any(
            id(value) in loaded for value in state_dict.values()
        ):
            pytest.fail(
                "CPU Unit cannot execute torch.load -> Module.load_state_dict. "
                "Move checkpoint restoration to Integration.",
                pytrace=False,
            )
        return restore(self, state_dict, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch, "load", read_weights)
        patch.setattr(torch.nn.Module, "load_state_dict", restore_weights)
        forbid(subprocess.Popen, "__init__", "subprocess.Popen")
        forbid(BaseProcess, "start", "multiprocessing.Process.start")
        forbid(os, "fork", "os.fork")
        for method in ("bind", "connect", "connect_ex", "listen"):
            forbid(socket.socket, method, f"socket.{method}")
        forbid(TestClient, "__init__", "TestClient")
        # Keep audio and metadata inspection independent of video codecs.
        for owner in (av.video.stream.VideoStream, av.video.codeccontext.VideoCodecContext):
            for method in ("encode", "decode"):
                forbid(owner, method, f"{owner.__name__}.{method}")
        for method in ("fit", "validate", "test", "predict", "save_checkpoint"):
            forbid(Trainer, method, f"Trainer.{method}")
        forbid(LightningModule, "load_from_checkpoint", "LightningModule.load_from_checkpoint")
        forbid(Optimizer, "load_state_dict", "Optimizer.load_state_dict")
        forbid(LRScheduler, "load_state_dict", "LRScheduler.load_state_dict")
        yield
