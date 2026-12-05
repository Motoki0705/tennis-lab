from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from sqlalchemy import Engine, update

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.db.models import Clip
from src.tennis_scene.analytics.db.statistics import generate_statistics
from src.tennis_scene.analytics.export import export_records
from src.tennis_scene.analytics.ingest.sequence_store import (
    SequenceComparison,
    persist_annotated_sequence,
)
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE
from src.tennis_scene.analytics.player_observations.candidates import SCHEMA
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    annotation_events,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    PlayerEvidence,
)
from src.tennis_scene.analytics.point_outcome.sequence.projection import (
    ESTIMATOR,
    project_sequence,
)
from src.tennis_web.tests.api_support import approve_for_matches, web_client
from tests.integration.tennis_scene.analytics.conftest import postgres_db as postgres_db
from tests.integration.tennis_scene.analytics.test_postgres import _access_rows
from tests.integration.tennis_scene.analytics.test_sequence_postgres import (
    _observations,
    _scoped_identity,
)

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


def test_read_api_selects_c16_by_each_matches_digest(
    postgres_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main(["db", "upgrade"]) == 0
    observed = _observations(tmp_path)
    [view] = observed.match.clips
    [clip] = observed.release.clips
    opening = clip.events[0]
    release = replace(observed.release, clips=(replace(clip, events=(opening,)),))
    match = replace(
        observed.match, clips=(replace(view, events=annotation_events((opening,))),)
    )
    observed = replace(
        observed,
        release=release,
        match=match,
        pins={**observed.pins, "v6_sums_sha256": release.sha256sums_sha256},
    )
    projection = project_sequence(
        match,
        PlayerEvidence({}, {}, {}),
        terminal_mode="unconstrained",
        sequence_rules="legacy",
    )
    registry = tmp_path / "c16"
    registry.mkdir()
    monkeypatch.setenv("TENNIS_WEB_C16_DIR", str(registry))
    with postgres_db.begin() as connection:
        owner = _access_rows(connection)["teams"]
    wanted = []
    for arena, end in enumerate((1, -1, None), 1):
        content = json.dumps(
            {
                "schema": SCHEMA,
                "dataset_id": release.dataset_id,
                "video_id": release.video_id,
                "identity": {"condition": "match_default"},
                "input_sha256": {
                    "benchmark_manifest": release.manifest_sha256,
                    "benchmark_sha256sums": release.sha256sums_sha256,
                },
                "opening_anchor": {
                    "source": "operator_opening_team_a_end",
                    "clip_id": clip.clip_id,
                    "source_event_id": opening.source_event_id,
                    "team_a_end": end,
                },
                "teams_by_player": {"a1": "A", "a2": "A", "b1": "B", "b2": "B"},
                "points": [
                    {
                        "clip_id": clip.clip_id,
                        "attempts": [
                            {
                                "source_event_id": opening.source_event_id,
                                "frame": opening.frame,
                                "observations": {
                                    f"team_{side}_end": {
                                        "status": "resolved",
                                        "candidates": [{"value": value}],
                                    }
                                    for side, value in (
                                        ("a", end),
                                        ("b", -end if end is not None else None),
                                    )
                                },
                            }
                        ],
                    }
                ],
            }
        ).encode()
        digest = sha256(content).hexdigest()
        if end is not None:
            (registry / f"{digest}.json").write_bytes(content)
        receipt = persist_annotated_sequence(
            postgres_db,
            owner,
            observed,
            projection,
            identity_condition="match_default",
            source_head="f" * 40,
            comparison=SequenceComparison(ESTIMATOR, f"{arena:064x}", digest),
        )
        match_id = receipt["match_context_id"]
        with postgres_db.begin() as connection:
            [clip_row] = export_records(
                connection, owner_team_id=owner, match_context_id=match_id
            )["clips"]
            _scoped_identity(connection, owner, clip_row["id"])
        generate_statistics(
            postgres_db,
            match_context_id=match_id,
            owner_team_id=owner,
            manifest_sha256=release.manifest_sha256,
            identity_manifest_sha256=release.manifest_sha256,
            mode=ANNOTATED_SEQUENCE,
            comparison_estimator=ESTIMATOR,
        )
        wanted.append((f"m-{match_id}", end))

    with web_client(postgres_db) as (client, schema):
        approve_for_matches(
            client,
            postgres_db,
            schema,
            [int(public_id.removeprefix("m-")) for public_id, _ in wanted],
        )
        summaries = client.get("/v0/matches").raise_for_status().json()
        assert [row["id"] for row in summaries] == [match_id for match_id, _ in wanted]
        assert all(row["metricsStatus"] == "current" for row in summaries)
        for public_id, end in wanted:
            detail = client.get(f"/v0/matches/{public_id}").raise_for_status().json()
            [point] = detail["points"]
            [shot] = point["shots"]
            if end is None:
                assert shot["courtEndSource"] is None
                assert shot["contact"] is None and shot["landing"] is None
                assert (
                    shot["contactMissingReason"]
                    == shot["landingMissingReason"]
                    == "court_end_input_unregistered"
                )
            else:
                assert shot["courtEndSource"] == "c16_player_observations"

        with postgres_db.begin() as connection:
            connection.execute(
                update(Clip)
                .where(Clip.id == clip_row["id"])
                .values(
                    metadata_json={
                        **clip_row["metadata_json"],
                        "review_state": "updated",
                    }
                )
            )
        assert client.get(f"/v0/matches/{wanted[-1][0]}").status_code == 409
        statuses = {
            row["id"]: row["metricsStatus"]
            for row in client.get("/v0/matches").raise_for_status().json()
        }
        assert statuses == {
            wanted[0][0]: "current",
            wanted[1][0]: "current",
            wanted[2][0]: "stale",
        }
