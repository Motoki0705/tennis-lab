from __future__ import annotations

import tracemalloc
from datetime import UTC, datetime
from hashlib import sha256
from io import StringIO

from src.tennis_scene.analytics.db.statistics import (
    INPUT_TABLES,
    annotated_sequence_generation,
)
from src.tennis_scene.analytics.export import write_json
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE, METRIC_DEFINITIONS
from src.tennis_scene.analytics.statistics_attribution import Tables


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
