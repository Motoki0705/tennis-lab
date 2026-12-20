from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.synthetic_data_generation.dataset.court.rendering.nht import (
    _discard_stale_shard,
)
from src.synthetic_data_generation.dataset.court.schema import (
    CourtDatasetSchemaVersion,
)
from src.synthetic_data_generation.dataset.court.shards import (
    StaleCourtShardError,
    inspect_rendered_sample,
    load_attempt_local_shard,
    validate_rendered_sample,
    write_attempt_shard_marker,
)
from tests.support.synthetic_data_generation.dataset.court.shards_fixtures import (
    _rendered,
    _sample,
)


def test_shard_reuse_is_attempt_local_and_semantically_validated(
    tmp_path: Path,
) -> None:
    sample = _sample()
    shard_root = tmp_path / "shard-000"
    _rendered(shard_root, sample)
    write_attempt_shard_marker(
        shard_root,
        attempt_token="attempt-a",
        shard_id="shard-000",
        samples=(sample,),
    )
    reused = load_attempt_local_shard(
        shard_root,
        attempt_token="attempt-a",
        shard_id="shard-000",
        samples=(sample,),
    )
    assert reused is not None and reused[0].sample == sample
    with pytest.raises(StaleCourtShardError):
        load_attempt_local_shard(
            shard_root,
            attempt_token="attempt-b",
            shard_id="shard-000",
            samples=(sample,),
        )


@pytest.mark.parametrize(
    ("schema_version", "attempt_token", "shard_schema", "dataset_schema", "other"),
    [
        (
            CourtDatasetSchemaVersion.V2,
            "attempt-v2",
            "court_render_shard_attempt_v2",
            "canonical_court_dataset_v2",
            CourtDatasetSchemaVersion.V3,
        ),
        (
            CourtDatasetSchemaVersion.V3,
            "attempt-v3",
            "court_render_shard_attempt_v3",
            "canonical_court_dataset_v3",
            CourtDatasetSchemaVersion.V2,
        ),
    ],
)
def test_singleton_shard_marker_binds_dataset_schema_and_rejects_mixed_reuse(
    tmp_path: Path,
    schema_version: CourtDatasetSchemaVersion,
    attempt_token: str,
    shard_schema: str,
    dataset_schema: str,
    other: CourtDatasetSchemaVersion,
) -> None:
    sample = _sample()
    shard_root = tmp_path / "shard-000"
    _rendered(shard_root, sample)
    marker = write_attempt_shard_marker(
        shard_root,
        attempt_token=attempt_token,
        shard_id="shard-000",
        samples=(sample,),
        schema_version=schema_version,
    )
    payload = json.loads(marker.read_text(encoding="utf-8"))

    assert payload == {
        "schema": shard_schema,
        "attempt_token": attempt_token,
        "shard_id": "shard-000",
        "trajectory_group_ids": ["group-a"],
        "sample_ids": [sample.sample_id],
        "dataset_schema": dataset_schema,
    }
    assert (
        load_attempt_local_shard(
            shard_root,
            attempt_token=attempt_token,
            shard_id="shard-000",
            samples=(sample,),
            schema_version=schema_version,
        )
        is not None
    )
    with pytest.raises(ValueError, match="schema"):
        load_attempt_local_shard(
            shard_root,
            attempt_token=attempt_token,
            shard_id="shard-000",
            samples=(sample,),
            schema_version=other,
        )

    payload["dataset_schema"] = (
        "canonical_court_dataset_v3"
        if schema_version is CourtDatasetSchemaVersion.V2
        else "canonical_court_dataset_v2"
    )
    marker.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset schema"):
        load_attempt_local_shard(
            shard_root,
            attempt_token=attempt_token,
            shard_id="shard-000",
            samples=(sample,),
            schema_version=schema_version,
        )


def test_shard_inspection_reads_headers_without_repeating_value_scan(
    tmp_path: Path,
) -> None:
    rendered = _rendered(tmp_path / "shard-000", _sample())
    rgb = np.load(rendered.rgb_path, allow_pickle=False)
    rgb[0, 0, 0] = np.nan
    np.save(rendered.rgb_path, rgb, allow_pickle=False)

    inspect_rendered_sample(rendered)

    with pytest.raises(ValueError, match="non-finite"):
        validate_rendered_sample(rendered)


def test_stale_shard_recovery_is_attempt_root_bounded(tmp_path: Path) -> None:
    attempt_root = tmp_path / "attempt"
    stale = attempt_root / "renders" / "shard-000"
    stale.mkdir(parents=True)
    (stale / "partial.bin").write_bytes(b"partial")

    _discard_stale_shard(stale, attempt_root=attempt_root)

    assert not stale.exists()
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(ValueError, match="outside the attempt root"):
        _discard_stale_shard(outside, attempt_root=attempt_root)
