"""Pinned Qwen3.5/3.8. The native text envelope differs from Qwen4."""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from numpy.typing import NDArray
from safetensors import safe_open
from torch import Tensor, nn

from src.tasks.event_vlm.evaluation.model_files import (
    model_file_digests,
    model_identity_sha256,
    model_snapshot,
)
from src.tasks.event_vlm.vlm_inputs import load_inputs

from .backbones import QWEN, Backbone
from .inputs import TRANSFORMERS, Batch, Row, encode
from .prefill import differences

CHAT = "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|><|im_end|>\n"
PROMPT = dict(
    template=CHAT,
    enable_thinking=False,
    add_generation_prompt=False,
    first_video_position=10,
    qwen4_first_video_position=24,
    system_message=False,
    outer_video_delimiters=False,
)


def sequence_length(frames: int) -> int:
    # These two tokenizers use one token per decimal digit. Each timestamp
    # occupies 6 or 7 tokens, with the first 10.0 at the pair starting at 300.
    t = (frames + 1) // 2
    return 5 + 344 * t + max(0, t - 150)


def processor(config: Backbone, cache: Path) -> Any:
    import transformers

    if transformers.__version__ != TRANSFORMERS:
        raise RuntimeError(f"Use the Transformers {TRANSFORMERS} overlay")
    return load_inputs(
        QWEN[config.name], cache_dir=cache, local_files_only=True
    ).processor


def prepare(proc: Any, rgb: NDArray[np.uint8]) -> Batch:
    n = len(rgb)
    chat = proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "video"}]}],
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=False,
    )
    if chat != CHAT or not n or rgb.shape[1:] != (448, 768, 3) or rgb.dtype != np.uint8:
        raise ValueError("Unexpected video-only template or pixels")
    batch = dict(
        proc(
            text=[chat],
            videos=[rgb],
            video_metadata=[
                dict(fps=30, total_num_frames=n, frames_indices=list(range(n)))
            ],
            do_sample_frames=False,
            do_resize=False,
            cap_pixels_per_frame=False,
            return_tensors="pt",
        )
    )
    batch.pop("video_metadata", None)
    t = (n + 1) // 2
    parts = []
    for i in range(0, n, 2):
        center = (i / 30 + min(i + 1, n - 1) / 30) / 2
        parts.append(
            f"<{center:.1f} seconds><|vision_start|>"
            + "<|video_pad|>" * 336
            + "<|vision_end|>"
        )
    text = "<|im_start|>user\n" + "".join(parts) + "<|im_end|>\n"
    ids = batch["input_ids"]
    mask = ids == proc.video_token_id
    if (
        batch["video_grid_thw"].tolist() != [[t, 28, 48]]
        or batch["pixel_values_videos"].shape != (t * 1344, 1536)
        or ids.shape != (1, sequence_length(n))
        or int(mask.sum()) != t * 336
        or int(mask[0].nonzero()[0]) != PROMPT["first_video_position"]
        or proc.tokenizer.decode(
            ids[0], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        != text
        or not torch.equal(batch["mm_token_type_ids"], mask.long() * 2)
        or not batch["attention_mask"].all()
    ):
        raise ValueError("Qwen video token order, timestamp or grid mismatch")
    return batch


def compare_pixels(batch: Batch, rgb: NDArray[np.uint8], q4: Any) -> Row:
    # Both native template validators independently check every timestamp and
    # marker. Compare the physical patch data and the modality layout, not IDs.
    ref = encode(q4, rgb)
    if any(
        not torch.equal(batch[k], ref[k])
        for k in ("pixel_values_videos", "video_grid_thw")
    ) or not torch.equal(
        batch["mm_token_type_ids"][:, 3:-2], ref["mm_token_type_ids"][:, 17:-3]
    ):
        raise ValueError("Different Qwen4 video patches or token layout")
    return dict(
        pixels_equal=True,
        video_layout_equal=True,
        qwen4_tokens=ref["input_ids"].shape[1],
    )


def load(config: Backbone, cache: Path) -> tuple[Any, Row]:
    from transformers import Qwen3_5ForConditionalGeneration

    root = model_snapshot(cache, QWEN[config.name])
    index = json.loads((root / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    digests = model_file_digests(root)
    shards = {k: v for k, v in digests.items() if k.endswith(".safetensors")}
    if (
        set(index.values()) != shards.keys()
        or len(shards) != {"q35": 2, "q38": 18}[config.name]
    ):
        raise ValueError("Missing or extra Qwen shards")
    for shard, digest in shards.items():
        path = root / shard
        # Only the first link names the model's LFS SHA-256. Its target may
        # itself link to a shared store that uses a different key.
        if path.is_symlink() and path.readlink().name != digest:
            raise ValueError(f"Corrupt HF blob {shard}")
        with safe_open(path, framework="pt", device="cpu") as reader:
            if set(reader.keys()) != {key for key, v in index.items() if v == shard}:
                raise ValueError(f"Unexpected weights in {shard}")
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.bfloat16,
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
        attn_implementation="sdpa",
    )
    cfg = model.model.language_model.config
    expected = set(model.state_dict())
    if (
        model.config.tie_word_embeddings
        and model.lm_head.weight is model.model.language_model.embed_tokens.weight
    ):
        # 4B stores the input embedding only.
        expected.discard("lm_head.weight")
    excluded = sorted(key for key in index if key.startswith("mtp."))
    if (
        any(info.values())
        or set(index) - set(excluded) != expected
        or cfg.hidden_size != config.spec.channels
        or cfg._attn_implementation != "sdpa"
        or list(cfg.layer_types)
        != (["linear_attention"] * 3 + ["full_attention"])
        * (cfg.num_hidden_layers // 4)
        or cfg.num_hidden_layers != {"q35": 32, "q38": 64}[config.name]
    ):
        raise ValueError(f"Invalid LM configuration or checkpoint {info}")
    # No generation or multi-token prediction. Do not move the unused LM head.
    return model.model, dict(
        weights_sha256=shards,
        model_files_sha256=model_identity_sha256(digests),
        excluded_mtp=excluded,
        prompt=PROMPT,
        transformers=TRANSFORMERS,
    )


def _bindings(fn: Any) -> Row:
    if isinstance(fn, nn.Module):
        fn = inspect.getclosurevars(fn.forward).nonlocals["func"]
    return dict(inspect.getclosurevars(fn).nonlocals)


def compare_gdn(
    fast: Any, reference: Any, args: tuple[Tensor, ...], kwargs: Row
) -> Row:
    size = min(256, args[0].size(1))
    x = tuple(t[:, :size].contiguous() for t in args)
    params = dict(
        g=kwargs["g"][:, :size].contiguous(),
        beta=kwargs["beta"][:, :size].contiguous(),
        initial_state=None,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )

    def timed(fn: Any) -> tuple[Tensor, Tensor, float]:
        start = time.monotonic()
        y, state = fn(*x, **params)
        return y.cpu(), state.cpu(), time.monotonic() - start

    a, state_a, compile_s = timed(fast)
    a, state_a, fast_s = timed(fast)
    b, state_b, ref_s = timed(reference)
    return dict(
        tokens=size,
        first_call_s=compile_s,
        fast_s=fast_s,
        sequential_s=ref_s,
        output=differences(a.flatten(2), b.flatten(2)),
        final_state=differences(state_a.flatten(2), state_b.flatten(2)),
    )


@contextmanager
def fast_gdn(*, benchmark: bool) -> Iterator[Row]:
    """Select the resolved FLA entry point explicitly, with no fallback."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    if any(version(lib) != "0.6.2" for lib in ("flash-linear-attention", "fla-core")):
        raise RuntimeError("Expected the pinned FLA overlay")
    report: Row = dict(fla=version("fla-core"), calls=0)
    ref = _bindings(m.torch_recurrent_gated_delta_rule)["torch_function"]

    def checked(wrapper: Any) -> Any:
        bindings = _bindings(wrapper)
        impl = bindings["implementation"]
        required = {
            "g",
            "beta",
            "initial_state",
            "output_final_state",
            "use_qk_l2norm_in_kernel",
        }
        if not impl.__module__.startswith(
            "fla.ops.gated_delta_rule."
        ) or not required.issubset(bindings["applicable_params"]):
            raise RuntimeError(f"Missing fast GDN kernel {impl}")
        report[impl.__name__] = impl.__module__

        def run(*args: Tensor, **kwargs: Any) -> Any:
            if not args[0].is_cuda or kwargs.get("cu_seqlens") is not None:
                raise RuntimeError("Expected one unpacked CUDA stream")
            if benchmark and not report["calls"]:
                report["probe"] = compare_gdn(impl, ref, args, kwargs)
            report["calls"] += 1
            return impl(
                *args,
                **{
                    k: v
                    for k, v in kwargs.items()
                    if k in bindings["applicable_params"]
                },
            )

        return run

    with (
        patch.object(
            m, "torch_chunk_gated_delta_rule", checked(m.torch_chunk_gated_delta_rule)
        ),
        patch.object(
            m,
            "torch_recurrent_gated_delta_rule",
            checked(m.torch_recurrent_gated_delta_rule),
        ),
    ):
        yield report
    if not report["calls"]:
        raise RuntimeError("No FLA GDN calls observed")
