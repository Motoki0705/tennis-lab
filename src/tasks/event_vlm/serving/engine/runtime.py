"""vLLM process entry point, run by the pinned serving environment."""

from __future__ import annotations

import json
import sys
from importlib.metadata import version

from src.tasks.event_vlm.evaluation.vllm_video import (
    VIDEO_LOADER,
    PresampledVideoLoader,
)


def register_video_loader() -> None:
    if version("vllm").partition("+")[0] != "0.34.0":
        raise RuntimeError("Serving requires vLLM 0.34.0")
    from vllm.multimodal.video import (  # type: ignore[import-not-found]
        VIDEO_LOADER_REGISTRY,
    )

    VIDEO_LOADER_REGISTRY.register(VIDEO_LOADER)(PresampledVideoLoader)


def main() -> None:
    register_video_loader()
    import torch
    from vllm.entrypoints.cli.main import (  # type: ignore[import-not-found]
        main as vllm_main,
    )

    print(
        json.dumps(
            {
                "event": "vllm_runtime",
                "python": sys.version.split()[0],
                "vllm": version("vllm"),
                "torch": version("torch"),
                "cuda": torch.version.cuda,
                "transformers": version("transformers"),
                "xgrammar": version("xgrammar"),
            }
        ),
        flush=True,
    )
    vllm_main()


if __name__ == "__main__":
    main()
