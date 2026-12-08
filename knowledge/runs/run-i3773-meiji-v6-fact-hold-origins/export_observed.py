"""Export scenes for observed boundaries without defining a scoring alignment."""

import sys
from pathlib import Path

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.export import json_export_bytes
from src.tennis_scene.analytics.facts.reader import project_facts, read_fact_tables
from src.tennis_scene.analytics.facts.scenes import export_scenes
from src.tennis_scene.analytics.hitter_v4 import FileRef
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark


def main() -> None:
    _, match, release_arg, manifest_sha, data_arg, output_arg = sys.argv
    release = Path(release_arg)
    data = Path(data_arg)
    benchmark = IdentityBenchmark.load(release, manifest_sha)
    manifest = FileRef(release / "manifest.json", manifest_sha).read_json()
    engine = analytics_engine()
    try:
        with engine.connect().execution_options(
            isolation_level="REPEATABLE READ", postgresql_readonly=True,
        ) as connection:
            tables, scope = read_fact_tables(
                connection, ingest_run_id=None, match_context_id=int(match), owner_team_id=1,
            )
    finally:
        engine.dispose()
    [ingest] = tables["ingest_runs"]
    assert ingest["v4_manifest_sha256"] == manifest_sha
    assert ingest["summary_json"]["point_inference"]["boundaries"] == "observed"
    assert {clip["clip_id"] for clip in tables["clips"]} == benchmark.clips.keys()
    ledger = project_facts(tables, scope)
    scenes = export_scenes(
        ledger, {}, tables, benchmark, {clip["clip_id"]: clip for clip in manifest["clips"]},
        release, data,
    )
    Path(output_arg).write_bytes(json_export_bytes(scenes))


if __name__ == "__main__":
    main()
