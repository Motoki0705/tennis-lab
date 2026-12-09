"""Render reference inputs through the pinned LLM.chat path without loading weights."""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from .runtime import register_video_loader


def main() -> None:
    # Stdout belongs to the JSONL protocol. vLLM sends diagnostics to stderr.
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        from vllm.config import VllmConfig  # type: ignore[import-not-found]
        from vllm.engine.arg_utils import EngineArgs  # type: ignore[import-not-found]
        from vllm.entrypoints.common.offline import (  # type: ignore[import-not-found]
            OfflineInferenceMixin,
        )
        from vllm.renderers.registry import (  # type: ignore[import-not-found]
            renderer_from_config,
        )

        register_video_loader()
        snapshot = Path(sys.argv[1])
        arguments = EngineArgs(
            model=str(snapshot),
            tokenizer=str(snapshot),
            dtype="bfloat16",
            max_model_len=int(sys.argv[2]),
            limit_mm_per_prompt={"image": 0, "video": 2},
            mm_processor_cache_gb=0,
            media_io_kwargs={
                "video": {"video_backend": "tennis_lab_presampled", "num_frames": -1}
            },
        )

        class ReferenceRenderer(OfflineInferenceMixin):
            # LLM provides these to the same _preprocess_chat_one method.
            model_config = arguments.create_model_config()
            renderer = renderer_from_config(VllmConfig(model_config=model_config))
            chat_template = (snapshot / "chat_template.jinja").read_text(
                encoding="utf-8"
            )

        reference = ReferenceRenderer()
        for line in sys.stdin:
            args = json.loads(line)
            rendered = reference._preprocess_chat_one(**args)
            ids = rendered["prompt_token_ids"]
            print(json.dumps(ids), file=output, flush=True)


if __name__ == "__main__":
    main()
