"""Tests for the canonical SLCS annotation reader boundary."""

from __future__ import annotations

import importlib

import pytest

from src.tennis_scene.generate_dataset.manifest import (
    DatasetManifestError,
    split_clip_id,
    validate_id_component,
)


def test_manifest_symbols_are_consumed_from_canonical_module() -> None:
    assert split_clip_id("match_001/clip_000") == ("match_001", "clip_000")
    with pytest.raises(DatasetManifestError):
        split_clip_id("../x/clip")
    with pytest.raises(DatasetManifestError):
        validate_id_component("..", field_name="video_id")


def test_removed_contract_module_has_no_forwarding_path() -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.tasks.slcs.data.contract")


def test_test_only_dataset_builder_has_no_production_module() -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.tasks.slcs.data.synthetic")
