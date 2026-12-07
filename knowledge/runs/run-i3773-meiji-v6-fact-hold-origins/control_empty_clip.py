"""Replay V6 observed boundaries with the first train clip's event feed absent."""

import os
from dataclasses import replace
from pathlib import Path

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.export import json_export_bytes
from src.tennis_scene.analytics.ingest.auto import (
    read_auto_identities,
    read_auto_release,
    read_settings,
)
from src.tennis_scene.analytics.ingest.auto_store import persist_auto_ingest
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    V6_IDENTITY_LINKS,
    V6_MANIFEST,
)


def main() -> None:
    if not os.environ.get("TENNIS_ANALYTICS_EXPECTED_CLUSTER"):
        raise ValueError("Set the expected cluster for the dedicated V6 database")
    meiji = Path(os.environ["DATA_ROOT"]) / "tennis_multiview/processed/meiji_4cam"
    settings = read_settings(Path("knowledge/runs/run-i2935-v5-analytics-modes/match-settings.json"))
    identities = read_auto_identities(
        meiji / "benchmarks/multiview-v6-identity" / V6_MANIFEST / "match_default",
        V6_IDENTITY_LINKS,
    )
    release = read_auto_release(
        meiji / "benchmarks/multiview-v6", V6_MANIFEST, settings, identities, None
    )
    first = min(release.clips, key=lambda clip: (clip.start, clip.end, clip.clip.clip_id))
    assert first.split == "train" and first.stream.events
    condition = {"omitted_event_feed": first.clip.clip_id, "input": first.stream.input_sha256}
    stream = replace(
        first.stream,
        events=(),
        coverage=(),
        provenance={**first.stream.provenance, "unconfirmed_refinement": []},
    )
    controlled = replace(
        release,
        clips=tuple(replace(clip, stream=stream) if clip is first else clip for clip in release.clips),
    )
    engine = analytics_engine()
    try:
        result = persist_auto_ingest(
            engine, 1, controlled, settings, identities, oracle_clip_boundaries=False,
            condition_sha256=digest_json(condition),
        )
    finally:
        engine.dispose()
    captured = {**result, **condition}
    (Path(os.environ["OUT"]) / "controlled-ingest.json").write_bytes(json_export_bytes(captured))


if __name__ == "__main__":
    main()
