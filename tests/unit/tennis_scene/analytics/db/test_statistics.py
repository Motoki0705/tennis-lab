from __future__ import annotations

import tracemalloc
from datetime import UTC, datetime
from hashlib import sha256
from io import StringIO

from src.tennis_scene.analytics.db.statistics import (
    INPUT_TABLES,
    PRACTICAL_STATISTICS_VERSION,
    _fingerprint,
    annotated_sequence_generation,
    positioning_input_sha256,
)
from src.tennis_scene.analytics.export import write_json
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE, METRIC_DEFINITIONS
from src.tennis_scene.analytics.statistics_attribution import Tables


def test_only_best_generation_depends_on_estimation_support() -> None:
    strict = InputPolicy.for_mode("gt")
    best = InputPolicy.for_mode("gt", best_estimate=True)
    tables: Tables = {table: [] for table in (*INPUT_TABLES, "player_position_samples")}
    quality: dict[str, object] = {"contact_x_side": 1}
    tables["shot_geometry_features"].append({"quality_json": quality})

    def pins() -> tuple[str, str, str]:
        return (
            _fingerprint(tables, strict, version=PRACTICAL_STATISTICS_VERSION),
            positioning_input_sha256(tables, best),
            _fingerprint(tables, best, version=PRACTICAL_STATISTICS_VERSION),
        )

    old = pins()
    quality["estimation_support"] = {"contact": {"frame": 10}}
    refreshed = pins()
    assert refreshed[:2] == old[:2] and refreshed[2] != old[2]
    assert "estimation_support" in quality
    metadata: dict[str, object] = {"inactive_ball_intervals": []}
    tables["clips"].append({"metadata_json": metadata})
    before_bounces = pins()
    metadata["adopted_bounce_positions"] = {"b": {"frame": 31, "xyz_m": [1.2, -4.0, 0.2]}}
    with_bounces = pins()
    assert with_bounces[:2] == before_bounces[:2] and with_bounces[2] != before_bounces[2]
    assert "adopted_bounce_positions" in metadata
    tables["player_position_samples"].append({"id": 1, "estimation_support": None})
    before_window = pins()
    tables["player_position_samples"][0]["estimation_support"] = {"window": {"valid_frames": [9]}}
    with_window = pins()
    assert with_window[:2] == before_window[:2] and with_window[2] != before_window[2]
    quality["contact_x_side"] = -1
    assert all(a != b for a, b in zip(pins(), with_window, strict=True))


def test_sequence_generation_hashes_large_inputs_in_bounded_memory() -> None:
    policy = InputPolicy.for_mode(
        ANNOTATED_SEQUENCE, oracle=False, sequence_identity="match_default"
    )
    note = "観測" * 8192
    timestamp = datetime(2026, 12, 4, tzinfo=UTC)
    transitions = [
        {"option_index": i, "evidence": {"note": note, "observed_at": timestamp}}
        for i in range(80)
    ]
    inputs: Tables = {table: [] for table in INPUT_TABLES}
    inputs["match_sequence_transitions"] = transitions
    legacy = StringIO()
    write_json(
        legacy,
        {
            "version": "analytics_statistics.v12",
            "input_policy": policy.to_record(),
            "definitions": {
                key: definition.definition_version
                for key, definition in METRIC_DEFINITIONS.items()
                if key != "position.zone_share"
            },
            "inputs": inputs,
        },
    )
    expected = sha256(legacy.getvalue().encode()).hexdigest()
    del legacy
    tables = {
        **inputs,
        "match_sequence_transitions": [
            {**row, "created_at": timestamp, "updated_at": timestamp}
            for row in transitions
        ],
    }

    was_tracing = tracemalloc.is_tracing()
    tracemalloc.start()
    tracemalloc.reset_peak()
    initial, _ = tracemalloc.get_traced_memory()
    try:
        actual = annotated_sequence_generation(tables, policy)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert actual == expected
    assert peak - initial < 512 * 1024
