"""Measure actual input and assistant tokens with the pinned CPU processors."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path
from typing import Any

import torch

from src.tasks.event_vlm.schema import PresentationClock
from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS, VideoFrames
from src.utils.io import write_json_atomic

from .adapters import EncodedChat, ModelAdapter, pack_chats, video_payloads
from .chat import Chat, Example, Variant, prepare_chat
from .release import Release

PROBE_BUDGETS = (2048, 4096, 8192)
PACK_LENGTH = 16384


def _variable_clip(row: Example) -> bool:
    clock = row.window.camera_views[0].window_clock
    return (
        isinstance(clock, PresentationClock)
        and len({b - a for a, b in pairwise(clock.frame_pts)}) > 1
    )


def measure(release: Release, cache: Path) -> dict[str, Any]:
    train = release.training("a1")
    adopted = release.training("a2")
    negative = next(row for row in adopted if row.label.status == "no_event")
    web = next(row for row in train if row.sport == "tennis" and _variable_clip(row))
    representatives: list[tuple[str, Example, Variant, bool]] = [
        ("v4-a1", negative, "a1", False),
        ("v4-a1-with-upstream-kind", negative, "a1", True),
        ("web-a1-irregular-pts", web, "a1", False),
    ]
    models = {}
    for model, spec in MODEL_SPECS.items():
        adapter = ModelAdapter.load(model, cache)
        rows = []
        pack_samples = []
        configurations = [
            *representatives,
            *(("v4-a2", row, "a2", False) for row in adopted),
        ]
        for sample, example, variant, hint in configurations:
            chat = prepare_chat(
                example, variant, for_training=True, show_upstream_kind=hint
            )
            videos = video_payloads(
                chat, release.media_root(example, for_training=True)
            )
            encoded = adapter.encode_payloads(chat, videos)
            labels = encoded.batch["labels"][0]
            supervised = labels[labels != -100].tolist()
            eos = adapter.inputs.tokenizer.eos_token_id
            if (
                not supervised
                or supervised[-1] != eos
                or supervised.count(eos) != 1
                or adapter.inputs.tokenizer.decode(supervised[:-1])
                != chat.assistant_text
            ):
                raise ValueError(
                    f"{model} assistant mask does not reproduce its answer"
                )
            rows.append(
                {
                    "sample": sample,
                    "candidate_id": example.candidate.candidate_id
                    if example.sport == "soft_tennis"
                    else None,
                    "class": example.label.subtype or example.label.status,
                    "frames_per_view": len(chat.plan.source_frames),
                    "settings": chat.plan.settings.model_dump(mode="json"),
                    "input_sha256": chat.plan.sha256,
                    **asdict(encoded.tokens),
                }
            )
            print(f"{model} {sample} total={encoded.length}", flush=True)
            if sample in ("v4-a1", "web-a1-irregular-pts") or (
                variant == "a2" and example is negative
            ):
                _check_prompt(adapter, chat, videos, encoded)
                pack_samples.append(encoded)
        packs = list(pack_chats(pack_samples, max_length=PACK_LENGTH))
        if sum(pack.labels.ne(-100).sum().item() for pack in packs) != sum(
            sample.tokens.output for sample in pack_samples
        ):
            raise ValueError(f"{model} packing changed the number of supervised tokens")
        budget_exceeded: dict[str, Any] = {}
        for limit in PROBE_BUDGETS:
            budget_exceeded[str(limit)] = dict(
                Counter(row["sample"] for row in rows if row["total"] > limit)
            )
        models[model] = {
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "context_length": adapter.inputs.context_length,
            "rows": rows,
            "budget_exceeded": budget_exceeded,
            "packing": {
                "max_length": PACK_LENGTH,
                "examples": len(pack_samples),
                "pack_boundaries": [pack.boundaries for pack in packs],
            },
        }
    return {"schema": "event_vlm.sft_tokens.v1", "models": models}


def _check_prompt(
    adapter: ModelAdapter,
    chat: Chat,
    videos: Sequence[VideoFrames],
    encoded: EncodedChat,
) -> None:
    prompt = adapter.inputs.encode_chat(chat.messages(), videos=videos)
    prefix = prompt["input_ids"][0]
    labels = encoded.batch["labels"][0]
    if (
        not torch.equal(encoded.batch["input_ids"][0, : len(prefix)], prefix)
        or not torch.all(labels[: len(prefix)] == -100)
        or labels[len(prefix)] == -100
    ):
        raise ValueError("The encoded assistant boundary differs from the prompt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--inputs", default=Path("data/event_vlm"), type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    release = Release.load(args.dataset, args.inputs, args.sha256)
    write_json_atomic(args.output, measure(release, args.cache))


if __name__ == "__main__":
    main()
