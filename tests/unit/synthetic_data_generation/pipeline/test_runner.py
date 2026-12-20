"""Definition-driven lifecycle, invalidation, target, and failure tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from src.synthetic_data_generation.pipeline import (
    DatasetTarget,
    StageName,
)
from src.synthetic_data_generation.pipeline.publication import (
    AtomicDirectoryPublication,
    AtomicPublicationUnavailableError,
)
from src.synthetic_data_generation.pipeline.registry import StageRegistry
from tests.support.synthetic_data_generation.pipeline.runner_fixtures import (
    _court_reuse_config_yaml,
    _registry,
    _request,
    _runner,
)


def test_preflight_failure_does_not_invalidate_completed_outputs(
    tmp_path: Path,
) -> None:
    first_registry, _ = _registry(payload="first")
    first = _runner(tmp_path, first_registry)
    first.run(_request(tmp_path))
    court_dataset = first.workspace.root / "datasets/court/dataset.json"
    before = court_dataset.read_text(encoding="utf-8")
    second_registry, handlers = _registry(payload="second")
    handlers[StageName.ALIGNMENT].fail_preflight = True
    second = _runner(tmp_path, second_registry)

    with pytest.raises(ValueError, match="preflight failed"):
        second.run(_request(tmp_path, from_stage=StageName.ALIGNMENT))

    assert court_dataset.read_text(encoding="utf-8") == before
    assert (second.workspace.root / "reconstruction/export/scene.json").exists()
    assert not second.workspace.transaction_root.exists()


def test_atomic_capability_failure_precedes_destructive_invalidation(
    tmp_path: Path,
) -> None:
    first_registry, _ = _registry(payload="first")
    first = _runner(tmp_path, first_registry)
    first.run(_request(tmp_path))
    court_dataset = first.workspace.root / "datasets/court/dataset.json"
    report = first.workspace.root / "report/report.json"

    def unavailable(source: Path, destination: Path, flags: int) -> None:
        raise AtomicPublicationUnavailableError("exchange unavailable")

    second_registry, _ = _registry(payload="second")
    definitions = {
        name: replace(definition)
        for name, definition in second_registry.definitions.items()
    }
    court = definitions[StageName.COURT_DATASET]
    definitions[StageName.COURT_DATASET] = replace(
        court,
        publication=AtomicDirectoryPublication(rename_operation=unavailable),
    )
    runner = _runner(tmp_path, StageRegistry(definitions))

    with pytest.raises(AtomicPublicationUnavailableError, match="unavailable"):
        runner.run(_request(tmp_path, from_stage=StageName.COURT_DATASET))

    assert court_dataset.read_text(encoding="utf-8") == "first"
    assert report.read_text(encoding="utf-8") == "first"


@pytest.mark.parametrize(
    ("nht", "from_stage", "targets"),
    (
        (
            {
                "backend": "mutated-cli",
                "training_python_path": "/runtime/python",
                "trainer_path": "/runtime/nht/train.py",
            },
            StageName.COURT_DATASET,
            frozenset({DatasetTarget.COURT}),
        ),
        (
            {
                "training_python_path": "/runtime/python",
                "trainer_path": "/runtime/nht/train.py",
            },
            StageName.COURT_DATASET,
            frozenset({DatasetTarget.COURT}),
        ),
        (
            {
                "backend": "public-cli",
                "training_python_path": "/runtime/python",
                "trainer_path": "/runtime/nht/train.py",
                "workspace_path": "/unowned/path",
            },
            StageName.COURT_DATASET,
            frozenset({DatasetTarget.COURT}),
        ),
        (
            {
                "backend": "public-cli",
                "training_python_path": " ",
                "trainer_path": "/runtime/nht/train.py",
            },
            StageName.COURT_DATASET,
            frozenset({DatasetTarget.COURT}),
        ),
        (
            {
                "backend": "public-cli",
                "training_python_path": "/runtime/python",
                "trainer_path": 7,
            },
            StageName.COURT_DATASET,
            frozenset({DatasetTarget.COURT}),
        ),
        (
            {
                "backend": "public-cli",
                "training_python_path": "/runtime/python",
                "trainer_path": "/runtime/nht/train.py",
            },
            StageName.ALIGNMENT,
            frozenset({DatasetTarget.COURT}),
        ),
    ),
    ids=(
        "existing-nht-value-mutated",
        "existing-nht-key-removed",
        "unrelated-nht-key-added",
        "added-path-is-blank",
        "added-path-is-not-a-string",
        "wrong-cursor",
    ),
)
def test_legacy_nht_path_additions_are_rejected_outside_exact_court_authority(
    tmp_path: Path,
    nht: dict[str, object],
    from_stage: StageName,
    targets: frozenset[DatasetTarget],
) -> None:
    all_targets = frozenset(DatasetTarget)
    legacy_yaml = _court_reuse_config_yaml(
        from_stage=StageName.INGEST,
        targets=all_targets,
        court_schema_version="v1",
        nht={"backend": "public-cli"},
    )
    first_registry, _ = _registry(payload="retained")
    first = _runner(tmp_path, first_registry, resolved_config_yaml=legacy_yaml)
    first.run(_request(tmp_path, targets=all_targets))
    resolved_config_before = first.workspace.resolved_config_path.read_bytes()
    requested_yaml = _court_reuse_config_yaml(
        from_stage=from_stage,
        targets=targets,
        court_schema_version="v2",
        nht=nht,
    )
    second_registry, handlers = _registry(payload="forbidden")
    second = _runner(tmp_path, second_registry, resolved_config_yaml=requested_yaml)

    with pytest.raises(ValueError, match="Resolved configuration changed"):
        second.run(_request(tmp_path, from_stage=from_stage, targets=targets))

    assert second.workspace.resolved_config_path.read_bytes() == resolved_config_before
    assert all(handler.execute_calls == 0 for handler in handlers.values())


def test_definition_rejects_handler_summary_type_at_execution(tmp_path: Path) -> None:
    registry, handlers = _registry(payload="bad")
    handlers[StageName.INGEST].invalid_summary = True
    runner = _runner(tmp_path, registry)

    with pytest.raises(TypeError, match="expected StageExecutionSummary"):
        runner.run(_request(tmp_path))

    persisted = json.loads(
        runner.workspace.run_manifest_path.read_text(encoding="utf-8")
    )
    assert persisted["stages"]["ingest"]["status"] == "failed"


def _tree_snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _alignment_reuse_config_yaml(*, updated: bool, mutation: str = "") -> str:
    config = yaml.safe_load(
        _court_reuse_config_yaml(
            from_stage=StageName.ALIGNMENT if updated else StageName.INGEST,
            targets=frozenset({DatasetTarget.COURT})
            if updated
            else frozenset(DatasetTarget),
            court_schema_version="v3" if updated else "v1",
            nht={"backend": "public-cli", "training_python_path": "/stable/python"},
        )
    )
    config.update(
        {
            "alignment": {"evidence_schema": "v14" if updated else "v11"},
            "roots": {"data": "/stable/data"},
            "camera": {"profile": "stable"},
            "profile": {"scene_id": "stable"},
        }
    )
    if updated:
        config["nht"]["trainer_path"] = "/runtime/trainer.py"
        config["dataset"]["blcs"] = {"schema": "changed-descendant"}
    if mutation in {"roots", "camera", "profile", "pipeline"}:
        config[mutation] = {"changed": True}
    elif mutation == "existing-nht":
        config["nht"]["training_python_path"] = "/different/python"
    elif mutation == "removed-nht":
        del config["nht"]["backend"]
    elif mutation == "extra-nht":
        config["nht"]["workspace_path"] = "/unowned/path"
    elif mutation == "blank-nht":
        config["nht"]["trainer_path"] = " "
    elif mutation == "nonstring-nht":
        config["nht"]["trainer_path"] = 7
    return yaml.safe_dump(config)


def test_alignment_config_upgrade_reuses_upstream_and_invalidates_all_descendants(
    tmp_path: Path,
) -> None:
    first_registry, _ = _registry(payload="retained")
    first = _runner(
        tmp_path,
        first_registry,
        resolved_config_yaml=_alignment_reuse_config_yaml(updated=False),
    )
    first.run(_request(tmp_path, targets=frozenset(DatasetTarget)))
    reconstruction = first.workspace.root / "reconstruction/export/scene.json"
    before = reconstruction.read_bytes()
    second_registry, handlers = _registry(payload="upgraded")
    second = _runner(
        tmp_path,
        second_registry,
        resolved_config_yaml=_alignment_reuse_config_yaml(updated=True),
    )
    second.run(
        _request(
            tmp_path,
            from_stage=StageName.ALIGNMENT,
            targets=frozenset({DatasetTarget.COURT}),
        )
    )
    assert reconstruction.read_bytes() == before
    assert handlers[StageName.INGEST].execute_calls == 0
    assert handlers[StageName.RECONSTRUCTION].execute_calls == 0
    assert handlers[StageName.ALIGNMENT].execute_calls == 1
    assert handlers[StageName.COURT_DATASET].execute_calls == 1
    assert not (second.workspace.root / "datasets/blcs").exists()
    assert not (second.workspace.root / "datasets/plcs").exists()
    assert (
        second.workspace.root / "alignment/alignment.json"
    ).read_text() == "upgraded"


@pytest.mark.parametrize(
    "mutation",
    [
        "roots",
        "camera",
        "profile",
        "pipeline",
        "existing-nht",
        "removed-nht",
        "extra-nht",
        "blank-nht",
        "nonstring-nht",
    ],
)
def test_alignment_config_upgrade_rejects_upstream_changes_before_mutation(
    tmp_path: Path,
    mutation: str,
) -> None:
    first_registry, _ = _registry(payload="retained")
    first = _runner(
        tmp_path,
        first_registry,
        resolved_config_yaml=_alignment_reuse_config_yaml(updated=False),
    )
    first.run(_request(tmp_path, targets=frozenset(DatasetTarget)))
    before = _tree_snapshot(first.workspace.root)
    second_registry, handlers = _registry(payload="forbidden")
    second = _runner(
        tmp_path,
        second_registry,
        resolved_config_yaml=_alignment_reuse_config_yaml(
            updated=True, mutation=mutation
        ),
    )
    with pytest.raises(ValueError, match="Resolved configuration changed"):
        second.run(
            _request(
                tmp_path,
                from_stage=StageName.ALIGNMENT,
                targets=frozenset({DatasetTarget.COURT}),
            )
        )
    assert _tree_snapshot(first.workspace.root) == before
    assert all(handler.execute_calls == 0 for handler in handlers.values())
