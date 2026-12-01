"""Saved replay inputs must explicitly identify the computation being repeated."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from src.tennis_scene.evaluation.body_placement import replay
from src.tennis_scene.evaluation.body_placement.replay import (
    PlacementClip,
    open_placement_clip,
)
from src.tennis_scene.motion_alignment.temporal import TemporalPlacementConfig
from src.tennis_scene.multiview_scene.inputs import INPUT_NODE
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256
from src.utils.io import json_value


def _config(
    saved: dict[str, object], overrides: dict[str, object] | None = None
) -> TemporalPlacementConfig:
    clip = cast(PlacementClip, SimpleNamespace(settings={"placement": saved}))
    config: TemporalPlacementConfig = PlacementClip.config(clip, overrides)
    return config


def test_replay_preserves_saved_solver_budget() -> None:
    saved = asdict(TemporalPlacementConfig(max_nfev=200))
    assert _config(saved).max_nfev == 200


def test_replay_rejects_missing_saved_fields_even_with_an_override() -> None:
    saved = asdict(TemporalPlacementConfig())
    del saved["max_nfev"]
    with pytest.raises(ValueError, match="Saved v5 .*missing: max_nfev"):
        _config(saved)
    with pytest.raises(ValueError, match="Saved v5 .*missing: max_nfev"):
        _config(saved, {"max_nfev": 80})
    with pytest.raises(ValueError, match="Saved v5 .*missing"):
        _config({})


def test_replay_rejects_unknown_saved_and_override_fields() -> None:
    saved = asdict(TemporalPlacementConfig())
    with pytest.raises(
        ValueError, match="Unknown fields in saved placement configuration: typo"
    ):
        _config({**saved, "typo": 1})
    with pytest.raises(ValueError, match="Unknown fields in replay overrides: typo"):
        _config(saved, {"typo": 1})


def test_replay_requires_explicit_overrides_for_new_runtime_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @dataclass(frozen=True)
    class ExtendedPlacementConfig(TemporalPlacementConfig):
        variant: str = "runtime-default"

    saved = asdict(TemporalPlacementConfig(max_nfev=137))
    monkeypatch.setattr(replay, "TemporalPlacementConfig", ExtendedPlacementConfig)
    with pytest.raises(
        ValueError, match="Replay requires explicit overrides for: variant"
    ):
        _config(saved)

    config = _config(saved, {"variant": "explicit", "max_nfev": 284})
    assert isinstance(config, ExtendedPlacementConfig)
    assert config.variant == "explicit"
    assert config.max_nfev == 284
    assert config.min_joints == saved["min_joints"]


@pytest.mark.parametrize(
    ("missing_node", "missing_port"),
    [
        ("body_view_selection", "tracked"),
        ("hmr2_features", "selection"),
        ("gvhmr", "features"),
    ],
)
def test_replay_rejects_missing_recipe_dependency_in_checksums_correct_store(
    tmp_path: Path, missing_node: str, missing_port: str
) -> None:
    source = ClipSource(
        "video_000/clip_001",
        tuple(
            SourceVideo(
                f"cam{view}", tmp_path / f"cam{view}.mp4", "a" * 64, 3, 30.0, 1280, 720
            )
            for view in range(4)
        ),
    )
    store = ClipStore(tmp_path, json_value(source))
    refs: dict[str, ArtifactRef] = {}
    for node, schema, version, bindings in (
        (INPUT_NODE, INPUT_NODE, 1, {}),
        ("body_view_selection", "body_view_selection", 1, {"tracked": INPUT_NODE}),
        ("hmr2_features", "hmr2_features", 1, {"selection": "body_view_selection"}),
        (
            "gvhmr",
            "body_parameters",
            2,
            {"selection": "body_view_selection", "features": "hmr2_features"},
        ),
        (
            "body_placement",
            "placed_bodies",
            1,
            {"tracked": INPUT_NODE, "recovered": "gvhmr"},
        ),
    ):
        refs[node] = store.publish(
            node,
            {},
            ArtifactCodec(dict),
            schema=schema,
            version=version,
            identity={"node": node},
            provenance={},
            dependencies={
                port: refs[producer]
                for port, producer in bindings.items()
                if (node, port) != (missing_node, missing_port)
            },
        )

    reader = StoreReader(store.index_path)
    # Every reference that the store declares is current and checksummed.
    assert reader.stale_dependencies("body_placement") == ()
    assert missing_port not in reader.descriptor(missing_node)["dependencies"]
    with pytest.raises(
        ValueError, match=rf"Saved {missing_node} dependencies .*{missing_port}"
    ):
        open_placement_clip(
            store.index_path, scene_sha256=dual_sha256(store.index_path)
        )
