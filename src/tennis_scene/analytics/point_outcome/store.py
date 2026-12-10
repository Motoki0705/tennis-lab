"""Store and replay scoped predictions without changing the source point ledger."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from sqlalchemy import Connection, Engine, Table, select
from sqlalchemy.dialects.postgresql import insert

from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.ingest.score_adapter import POINT_KEY, ScoredVideo
from src.tennis_scene.analytics.point_outcome.evaluation import (
    SCORING_VERSION,
    Prediction,
)
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.rules import InputMode
from src.tennis_scene.analytics.point_outcome.scoring import AnchorPolicy, ScoreChain
from src.tennis_scene.human_annotation.project import count_to_dict

_TABLES = Base.metadata.tables
_OUTCOME_KEY = (
    "owner_team_id",
    "clip_id",
    "point_key",
    "input_mode",
    "estimator_version",
    "input_sha256",
)
_SCORE_KEY = (
    "owner_team_id",
    "clip_id",
    "prediction_id",
    "anchor_policy",
    "estimator_version",
    "input_sha256",
)


def _store_once(
    connection: Connection, table: Table, values: dict[str, Any], key: Sequence[str]
) -> int:
    statement = (
        insert(table)
        .values(values)
        .on_conflict_do_nothing(index_elements=key)
        .returning(table.c.id)
    )
    inserted = connection.execute(statement).scalar_one_or_none()
    if inserted is not None:
        return int(inserted)
    existing = (
        connection.execute(
            select(table).where(*(table.c[name] == values[name] for name in key))
        )
        .mappings()
        .one()
    )
    if digest_json({name: existing[name] for name in values}) != digest_json(values):
        raise ValueError(
            f"{table.name} already contains different evidence under these input pins"
        )
    return int(existing["id"])


def _clip_scope(
    connection: Connection, owner: int, ingest_run: int, video: ScoredVideo
) -> dict[str, Any]:
    runs, matches, clips, points = (
        _TABLES[name] for name in ("ingest_runs", "match_contexts", "clips", "points")
    )
    run = (
        connection.execute(
            select(runs).where(runs.c.id == ingest_run, runs.c.owner_team_id == owner)
        )
        .mappings()
        .one_or_none()
    )
    if run is None or (
        run["dataset_id"],
        run["video_id"],
        run["match_manifest_sha256"],
        run["projects_json_sha256"],
    ) != (
        video.release.dataset_id,
        video.release.video_id,
        video.release.manifest_sha256,
        video.projects_sha256,
    ):
        raise ValueError("Ingest scope, match manifest and score ledger must match the evaluation")
    linked = clips.join(matches, clips.c.match_context_id == matches.c.id).outerjoin(
        points, (points.c.clip_id == clips.c.id) & (points.c.point_key == POINT_KEY)
    )
    rows = (
        connection.execute(
            select(
                clips.c.id,
                clips.c.clip_id,
                clips.c.visibility,
                clips.c.scene_npz_sha256,
                clips.c.annotation_sha256,
                points.c.point_key,
                points.c.match_point_key,
            )
            .select_from(linked)
            .where(
                matches.c.ingest_run_id == ingest_run,
                clips.c.owner_team_id == owner,
            )
        )
        .mappings()
        .all()
    )
    by_clip = {row["clip_id"]: row for row in rows}
    if len(rows) != len(by_clip) or by_clip.keys() != {
        scored.annotated_clip.clip_id for scored in video.clips
    }:
        raise ValueError("Ingest scope does not contain the same unique clip inventory")
    for scored in video.clips:
        clip = scored.annotated_clip
        row = by_clip[clip.clip_id]
        if (
            row["scene_npz_sha256"] != clip.provenance["scene_npz"]["sha256"]
            or row["annotation_sha256"]
            != clip.provenance["annotation_provenance"]["annotation_sha256"]
            or row["match_point_key"] != scored.match_point_key
        ):
            raise ValueError(
                f"{clip.clip_id}: ingest evidence or canonical point differs"
            )
    return by_clip


def persist_predictions(
    engine: Engine,
    owner: int,
    ingest_run: int,
    video: ScoredVideo,
    predictions: Mapping[InputMode, Mapping[str, Prediction]],
    scores: Mapping[InputMode, Mapping[AnchorPolicy, ScoreChain]],
    *,
    splits: Sequence[str],
) -> dict[str, int]:
    """Atomically persist (B). Rows with identical input pins are replayable."""
    if predictions.keys() != scores.keys():
        raise ValueError("Prediction and score streams differ")
    outcome_rows, score_rows = 0, 0
    with engine.begin() as connection:
        scope = _clip_scope(connection, owner, ingest_run, video)
        for mode, by_clip in predictions.items():
            ids = {}
            for clip_id, prediction in by_clip.items():
                clip = scope[clip_id]
                if (
                    prediction.clip_id != clip_id
                    or prediction.point_key != (clip["point_key"] or POINT_KEY)
                    or prediction.match_point_key != clip["match_point_key"]
                    or prediction.input_mode != mode
                ):
                    raise ValueError(
                        f"{clip_id}: prediction identity differs from the point ledger"
                    )
                evidence = prediction.outcome.to_record()
                ids[clip_id] = _store_once(
                    connection,
                    _TABLES["point_outcome_predictions"],
                    {
                        "owner_team_id": owner,
                        "clip_id": clip["id"],
                        "visibility": clip["visibility"],
                        "point_key": prediction.point_key,
                        "match_point_key": prediction.match_point_key,
                        "estimator_version": prediction.estimator_version,
                        "input_mode": mode,
                        "input_sha256": prediction.input_sha256,
                        "provenance_json": prediction.provenance,
                        **{
                            name: evidence.pop(name)
                            for name in (
                                "terminal_cause",
                                "winner_side",
                                "terminal_frame",
                                "terminal_time_s",
                            )
                        },
                        "evidence_json": evidence,
                    },
                    _OUTCOME_KEY,
                )
                outcome_rows += 1
            for policy, chain in scores[mode].items():
                provenance = {
                    "source": "predicted_point_outcomes+confirmed_anchors",
                    "estimator_version": SCORING_VERSION,
                    "input_mode": mode,
                    "anchor_policy": policy,
                    "match_manifest_sha256": video.release.manifest_sha256,
                    "projects_sha256": video.projects_sha256,
                    "splits": splits,
                    "point_stream_sha256": digest_json(
                        [
                            (
                                state.clip_id,
                                by_clip[state.clip_id].input_sha256
                                if state.clip_id in by_clip
                                else None,
                            )
                            for state in chain.states
                        ]
                    ),
                }
                input_hash = digest_json(provenance)
                for state in chain.states:
                    if state.clip_id not in ids:
                        continue
                    clip = scope[state.clip_id]
                    evidence = asdict(state)
                    for field in (
                        "clip_id",
                        "before",
                        "after",
                        "server",
                        "winner_team",
                    ):
                        del evidence[field]
                    _store_once(
                        connection,
                        _TABLES["point_score_predictions"],
                        {
                            "owner_team_id": owner,
                            "clip_id": clip["id"],
                            "visibility": clip["visibility"],
                            "prediction_id": ids[state.clip_id],
                            "estimator_version": SCORING_VERSION,
                            "anchor_policy": policy,
                            "input_sha256": input_hash,
                            "provenance_json": provenance,
                            "server_team": state.server,
                            "winner_team": state.winner_team,
                            "score_before_json": count_to_dict(state.before)
                            if state.before is not None
                            else None,
                            "score_after_json": count_to_dict(state.after)
                            if state.after is not None
                            else None,
                            "evidence_json": evidence,
                        },
                        _SCORE_KEY,
                    )
                    score_rows += 1
    return {
        "point_outcome_predictions": outcome_rows,
        "point_score_predictions": score_rows,
    }
