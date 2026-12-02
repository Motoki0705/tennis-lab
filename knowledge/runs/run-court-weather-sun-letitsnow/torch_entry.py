"""Apply the job-local CUDA allocation cap before running vendor Torch code."""

import json
import os
import resource
import runpy
import sys
from pathlib import Path
from time import monotonic

import torch


def main() -> None:
    budget = int(os.environ["W2_TORCH_LIMIT_BYTES"])
    visible = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(budget / visible, 1.0), 0)
    script = Path(sys.argv[1]).resolve(strict=True)
    sys.argv = [str(script), *sys.argv[2:]]
    sys.path.insert(0, str(script.parent))
    started = monotonic()
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        print(
            json.dumps(
                {
                    "event": "torch_process",
                    "seconds": monotonic() - started,
                    "torch_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "torch_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "rss_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
