"""Compare CPU RSS high-water increments of two local checkpoint writes."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import resource
import tempfile
from pathlib import Path

import torch
from lightning_fabric.plugins.io import TorchCheckpointIO


def measure(mode, directory, result):
    torch.set_num_threads(1)
    tensor = torch.arange(32 * 1024**2, dtype=torch.float32)
    checkpoint = {
        "global_step": 10,
        "state_dict": {"model.fixture": tensor},
        "optimizer_states": [{"state": {0: {"step": torch.tensor(10)}}}],
    }
    target = Path(directory) / f"{mode}.ckpt"
    # Linux reports ru_maxrss in KiB.
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if mode == "lightning":
        TorchCheckpointIO().save_checkpoint(checkpoint, target)
    else:
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as staged:
            torch.save(checkpoint, staged)
            staged.flush()
            os.fsync(staged.fileno())
        os.replace(staged.name, target)
    rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    restored = torch.load(target, map_location="cpu", mmap=True, weights_only=True)
    assert restored["global_step"] == 10
    assert restored["optimizer_states"][0]["state"][0]["step"].item() == 10
    assert torch.equal(restored["state_dict"]["model.fixture"], tensor)
    result.send(
        {
            "mode": mode,
            "tensor_bytes": tensor.numel() * tensor.element_size(),
            "save_rss_hwm_before_bytes": rss_before,
            "save_rss_hwm_after_bytes": rss_peak,
            "save_rss_hwm_increase_bytes": rss_peak - rss_before,
            "checkpoint_bytes": target.stat().st_size,
            "cpu_round_trip_values_equal": True,
        }
    )


def main() -> None:
    context = mp.get_context("fork")
    measurements = []
    with tempfile.TemporaryDirectory(prefix="court-a0-checkpoint-writer-") as directory:
        for mode in ("lightning", "direct_atomic_file"):
            output, writer = context.Pipe(duplex=False)
            with output, writer:
                job = context.Process(target=measure, args=(mode, directory, writer))
                job.start()
                writer.close()
                job.join()
                if job.exitcode != 0:
                    raise RuntimeError(f"{mode} writer exited with code {job.exitcode}")
                measurements.append(output.recv())
    print(json.dumps({"torch": torch.__version__, "writers": measurements}, indent=2))


if __name__ == "__main__":
    main()
