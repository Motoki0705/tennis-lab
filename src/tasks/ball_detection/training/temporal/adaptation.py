"""Record how the data of a fine-tuning stage differs from its parent's."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Any


def _identity(data: Mapping[str, Any]) -> dict[str, Any]:
    return dict(
        snapshot=data["snapshot"],
        clips_by_split=dict(Counter(data["splits"].values())),
        split_sha256=data["split_sha256"],
        teacher_frames=data.get("teacher_frames"),
    )


def describe_adaptation(
    origin: Mapping[str, Any], data: Mapping[str, Any], image_decode: Mapping[str, Any]
) -> dict[str, Any]:
    """``origin`` is the parent artifact's training record; the rest describes this run.

    A parent recorded with an older snapshot format is compared as it was saved.
    Listed test clips are refused: opening a manifest already reads their shared events.
    """
    if "test" in data["splits"].values():
        raise ValueError("Adaptation manifests must not list test clips")
    if origin["data"] == data and origin["image_decode"] == image_decode:
        raise ValueError(
            "Data and decoder equal the pretrained ones; fine-tune without adaptation"
        )
    return dict(
        origin=dict(data=_identity(origin["data"]), image_decode=origin["image_decode"]),
        current=dict(data=_identity(data), image_decode=image_decode),
    )
