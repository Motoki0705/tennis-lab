"""Compare complete recipe declarations with plans from the pre-split checkout."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.multiview_scene.configuration import MultiviewSceneConfig
from src.tennis_scene.multiview_scene.inputs import INPUT_NODE
from src.tennis_scene.multiview_scene.recipe import PreparedClip, make_clip_execution
from src.tennis_scene.pipeline.components.scene.monocular_plcs import (
    MonocularPLCSConfig,
    monocular_plcs_overrides,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.recipes.assets import (
    enabled_model_assets,
    publication_model_identities,
)
from src.tennis_scene.pipeline.recipes.standard import (
    standard_definition,
    standard_scene_node,
)
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ExecutionPlan,
)
from src.tennis_scene.pipeline.runtime.runner import ComponentRunner
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.utils.io import json_value
from tests.integration.tennis_scene.test_ecpose_recipe import (
    ecpose_config as ecpose_config,
)
from tests.integration.tennis_scene.test_fasthmr_recipe import (
    fast_config as fast_config,
)
from tests.unit.tennis_scene.pipeline.test_auto_pipeline import (
    materialize_assets,
    runtime,
)

FIXTURES = Path(__file__).with_name("fixtures")
BASELINE = FIXTURES / "recipe_graphs_before_split.json"


def _source(root: Path, cameras: int) -> ClipSource:
    return ClipSource(
        "video_000/clip_003",
        tuple(
            SourceVideo(f"cam{i}", root / f"cam{i}.mp4", "a" * 64, 3, 30.0, 1280, 720)
            for i in range(cameras)
        ),
    )


def _snapshot(
    execution: ClipExecution,
    root: Path,
    *,
    models: Mapping[str, Any] | None = None,
    court_checkpoint_sha: str | None = None,
) -> dict[str, Any]:
    def digest(value: Any) -> str:
        serialized = json.dumps(
            json_value(value), sort_keys=True, separators=(",", ":")
        )
        serialized = serialized.replace(str(root), "<fixture>")
        if court_checkpoint_sha is not None:
            # Torch serialization of the synthetic court checkpoint varies by version.
            serialized = serialized.replace(
                court_checkpoint_sha, "<court-checkpoint-sha256>"
            )
        return sha256(serialized.encode()).hexdigest()

    nodes = []
    for node in execution.nodes:
        ports = [
            f"{name}:{port.schema}@{port.version}<-{node.bindings[name]}"
            for name, port in node.io.inputs.items()
        ]
        flags = [f"after:{stage}" for stage in node.after_components]
        flags.extend(f"after_port:{port}" for port in node.io.after_all_inputs)
        if node.component_origin_only:
            flags.append("component_origin_only")
        if node.require_component is not None:
            flags.append("requires_component")
        if node.required_import_identity is not None:
            flags.append(f"pinned_import:{digest(node.required_import_identity)}")
        nodes.append(
            " ".join(
                (
                    node.name,
                    type(node.component).__name__,
                    f"{type(node.assembler).__name__}@{node.assembler.version}",
                    f"{node.io.output_schema}@{node.io.version}",
                    node.source,
                    f"settings:{digest(node.settings)}",
                    *flags,
                    *ports,
                )
            )
        )
    return {
        "scene_node": execution.scene_node,
        "publication_models": None
        if models is None
        else {stage: digest(identity) for stage, identity in models.items()},
        "nodes": nodes,
    }


def _assert_baseline(case: str, actual: dict[str, Any]) -> None:
    expected = json.loads(BASELINE.read_text(encoding="utf-8"))["cases"][case]
    # Ball points v5 updates the assembler, default current settings and connected ports.
    expected_nodes: list[str] = []
    for node in expected["nodes"]:
        if node.startswith("ball_points/"):
            node = node.replace("BallPointsInputAssembler@3", "BallPointsInputAssembler@4")
            node = node.replace(
                "settings:9746094f41980f26640dead6146b9852f494dd68d12d10cfb82f54f809716a25",
                "settings:1f0b17af7003f0186781820922a182f136d57277781422491d34e3a408d354ad",
            )
        expected_nodes.append(node.replace("ball_points@4", "ball_points@5"))
    assert actual["scene_node"] == expected["scene_node"]
    assert actual["publication_models"] == expected["publication_models"]
    assert actual["nodes"] == expected_nodes


@pytest.mark.parametrize(
    "case",
    [
        "standard",
        "standard_player_only",
        "standard_stage_only",
        "fasthmr",
        "ecpose",
        "monocular_plcs_single_view",
        "monocular_plcs_multi_view",
    ],
)
def test_standard_family_graph(
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    monkeypatch.delenv("TENNIS_LAB_DINO_EXTENSION", raising=False)
    if case == "fasthmr":
        cfg = request.getfixturevalue("fast_config")
    elif case == "ecpose":
        cfg = request.getfixturevalue("ecpose_config")
    else:
        options = {
            "standard": ("gvhmr.enabled=true",),
            "standard_player_only": (
                "court_side.evidence=player",
                "ball_detection.enabled=false",
                "ball_reconstruction.enabled=false",
            ),
            "standard_stage_only": (
                "person_observations.enabled=false",
                "player_reconstruction.enabled=false",
                "ball_detection.enabled=false",
                "ball_reconstruction.enabled=false",
                "execution.ball_detection=load",
                "execution.ball_points=load",
                "execution.court_side=load",
            ),
        }.get(case, ())
        cfg = runtime(tmp_path, overrides=options)
        if case == "standard_stage_only":
            cfg = replace(cfg, event_detection=None)
        materialize_assets(
            enabled_model_assets(cfg).values(), tmp_path, court=cfg.court_kp
        )

    source = _source(tmp_path, 1 if case == "monocular_plcs_single_view" else 3)
    overrides = None
    if case.startswith("monocular_plcs_"):
        checkpoint = cfg.roots.checkpoint_root / "plcs.ckpt"
        checkpoint.write_bytes(b"monocular PLCS graph fixture")
        overrides = monocular_plcs_overrides(
            source.camera_ids,
            MonocularPLCSConfig(checkpoint=checkpoint, device="cpu"),
            path_resolver=cfg.resolver,
            single_view_camera_id="cam0" if len(source.camera_ids) == 1 else None,
        )
    nodes = standard_definition(
        cfg, source, code_identity="recipe-graph-fixture", overrides=overrides
    )
    store = ClipStore(tmp_path / "store", json_value(source))
    runner = ComponentRunner(nodes, store, scene_node=standard_scene_node(cfg))
    models = (
        publication_model_identities(cfg) if cfg.event_detection is not None else None
    )
    court_sha = cfg.court_kp.asset_catalog.file_identity(cfg.court_kp.checkpoint)[
        "sha256"
    ]
    _assert_baseline(
        case,
        _snapshot(
            runner.plan.clips[source.clip_id],
            tmp_path,
            models=models,
            court_checkpoint_sha=court_sha,
        ),
    )


@pytest.mark.parametrize("prepare_only", [True, False], ids=["prepare", "run"])
def test_multiview_graph(tmp_path: Path, prepare_only: bool) -> None:
    batch = (FIXTURES / "multiview_saved_batch.yaml").read_text(encoding="utf-8")
    cfg = MultiviewSceneConfig.from_batch_yaml(
        batch.replace("TEST_PROJECT_ROOT", str(tmp_path))
    )
    materialize_assets(cfg.people.body_assets().values(), tmp_path)
    source = _source(tmp_path, 3)
    store = ClipStore(tmp_path / "store", json_value(source))
    ref = ArtifactRef("fixed", "frozen_inputs.json", "b" * 64, INPUT_NODE, 1, "c" * 64)
    pins = {
        "players_per_side": 1,
        "ball": {"sha256": "d" * 64},
        "alignment": {},
        "external_ball": False,
    }
    clip = PreparedClip(source, store, ref, pins, (-1, 1), tmp_path / "legacy.json")
    plan = ExecutionPlan(
        [
            make_clip_execution(
                clip, cfg, "recipe-graph-fixture", prepare_only=prepare_only
            )
        ]
    )
    case = "multiview_prepare" if prepare_only else "multiview_run"
    _assert_baseline(case, _snapshot(plan.clips[source.clip_id], tmp_path))
