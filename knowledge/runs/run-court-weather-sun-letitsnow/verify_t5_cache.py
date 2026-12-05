"""Verify the smoke prompt caches using the pinned CogVideoX T5 on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
from pathlib import Path
from time import monotonic

import torch
from diffusers import CogVideoXVideoToVideoPipeline
from huggingface_hub import snapshot_download
from transformers import T5EncoderModel, T5Tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache_directory", type=Path)
    args = parser.parse_args()
    model = json.loads(Path(__file__).with_name("vendor.json").read_text())["model"]
    model_id = model["url"].removeprefix("https://huggingface.co/")
    revision = model["revision"]
    started = monotonic()
    snapshot = Path(
        snapshot_download(model_id, revision=revision, local_files_only=True)
    )
    dtype = torch.bfloat16
    encoder = (
        T5EncoderModel.from_pretrained(
            snapshot / "text_encoder",
            torch_dtype=dtype,
            local_files_only=True,
            use_safetensors=True,
            low_cpu_mem_usage=True,
        )
        .eval()
        .requires_grad_(False)
    )
    tokenizer = T5Tokenizer.from_pretrained(
        snapshot / "tokenizer", local_files_only=True
    )
    pipe = CogVideoXVideoToVideoPipeline(tokenizer, encoder, None, None, None)
    for effect in ("rain", "fog"):
        cache = args.cache_directory / f"{effect}-t5.pth"
        item = torch.load(cache, map_location="cpu", weights_only=True)
        key = item["key"]
        if (key["model"], key["revision"], key["dtype"]) != (
            model_id,
            revision,
            "bfloat16",
        ):
            raise ValueError(f"Unexpected model revision or dtype in {cache}")
        with torch.no_grad():
            positive, negative = pipe.encode_prompt(
                prompt=key["prompt"],
                negative_prompt=key["negative_prompt"],
                do_classifier_free_guidance=True,
                num_videos_per_prompt=1,
                device=torch.device("cpu"),
                dtype=dtype,
            )
        fresh = torch.cat((negative, positive), dim=0)
        torch.testing.assert_close(item["embeddings"], fresh, rtol=0, atol=0)
        with cache.open("rb") as handle:
            sha = hashlib.file_digest(handle, "sha256").hexdigest()
        print(
            json.dumps(
                {
                    "event": "t5_cache_verified",
                    "effect": effect,
                    "sha256": sha,
                    "shape": list(fresh.shape),
                    "seconds": monotonic() - started,
                    "rss_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
