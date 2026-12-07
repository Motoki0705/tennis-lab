"""Load the fixed V6 scopes and input pins in read-only transactions."""

import os
import subprocess
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from assessment import REVIEWED_SOURCES, SPLITS, Reference
from sqlalchemy.engine import make_url

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.statistics import read_statistics_tables
from src.tennis_scene.analytics.export import write_json
from src.tennis_scene.analytics.facts.reader import read_fact_tables
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.ingest.score_adapter import (
    MEIJI_PROJECTS_SHA256,
    read_scores,
)
from src.tennis_scene.analytics.ingest.v4_reader import MEIJI_V4_MANIFEST_SHA256
from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_V2_SHA256
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    parse_ground_truth,
    scored_clip_timeline,
)
from src.tennis_scene.analytics.point_outcome.sequence import baseline
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    V6_MANIFEST,
    read_meiji_observations,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    resolve_clip_timing,
)
from src.tennis_scene.analytics.point_outcome.sequence.opening import first_server_as_a
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    load_player_evidence,
)
from src.tennis_scene.analytics.point_outcome.sequence.projection import PLAYER_PINS
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.utils.configuration import PathResolver, RuntimePathRoots

GT_RELS = "point_outcome_gt_releases"
GT_TABLES = (GT_RELS, "point_outcome_gt_labels", "point_outcome_gt_serve_attempts")


CONTAINERS = {
    "reviewed_sequence": ("tennis-lab-3714-v6", 55616, "tennis_web_dev"),
    "auto": ("tennis-lab-3714-audit-v6", 55618, "tennis_analytics"),
}
GT_POLICY = OutcomeGtPolicy.from_args(TERMINAL_GT_V2_SHA256, REVIEWED_SOURCES, "high")


def connect_read_only(mode: str):
    container, port, database = CONTAINERS[mode]
    identity = subprocess.check_output(
        [
            "docker",
            "inspect",
            "--format",
            '{{index .Config.Labels "org.tennis-lab.tennis-web.v6-owner"}}'
            '{{range (index .NetworkSettings.Ports "5432/tcp")}} {{.HostIp}}:{{.HostPort}}{{end}}',
            container,
        ],
        text=True,
    ).strip()
    if identity != f"parent-3714 127.0.0.1:{port}":
        raise ValueError("Dedicated DB owner or port mismatch")
    variable = (
        "ISSUE3777_REVIEWED_DSN"
        if mode == "reviewed_sequence"
        else "ISSUE3777_AUTO_DSN"
    )
    url = make_url(os.environ[variable])
    if (url.host, url.port, url.database) != ("127.0.0.1", port, database) or url.query:
        raise ValueError("Only the pinned loopback scope is allowed")
    return analytics_engine(url)


def read_inputs(mode: str):
    engine = connect_read_only(mode)
    try:
        with engine.connect().execution_options(
            postgresql_readonly=True,
            isolation_level="REPEATABLE READ",
        ) as connection:
            if (
                connection.exec_driver_sql("SHOW transaction_read_only").scalar_one()
                != "on"
            ):
                raise ValueError("Analytics transaction is writable")
            tables, input_policy = read_statistics_tables(
                connection,
                1,
                1,
                mode,
                None,
                GT_POLICY if mode == "reviewed_sequence" else None,
                V6_MANIFEST,
            )
            facts, scope = read_fact_tables(
                connection, match_context_id=1, owner_team_id=1
            )
            for key, rows in facts.items():
                if tables.get(key, []) != rows:
                    raise ValueError(f"{mode}/{key}: fact and statistics inputs differ")
    finally:
        engine.dispose()
    gt_engine = connect_read_only("auto")
    try:
        with gt_engine.connect().execution_options(
            postgresql_readonly=True,
            isolation_level="REPEATABLE READ",
        ) as connection:
            if (
                connection.exec_driver_sql("SHOW transaction_read_only").scalar_one()
                != "on"
            ):
                raise ValueError("GT transaction is writable")
            truth, _ = read_fact_tables(connection, match_context_id=2, owner_team_id=1)
    finally:
        gt_engine.dispose()
    if Counter(row["split"] for row in tables["clips"]) != {
        "train": 47,
        "val": 11,
        "test": 11,
    }:
        raise ValueError("Expected the original V6 splits")
    missing = [name for name in GT_TABLES if not truth.get(name)]
    if missing:
        raise ValueError(
            f"Independent V6 reference scope requires populated tables: {missing}"
        )
    if (
        len(truth[GT_RELS]) != 1
        or truth[GT_RELS][0]["gt_sha256"] != TERMINAL_GT_V2_SHA256
    ):
        raise ValueError("GT DB is pinned to a different reference")
    if (
        truth["ingest_runs"][0]["v4_manifest_sha256"] != V6_MANIFEST
        or truth["ingest_runs"][0]["projects_json_sha256"] != MEIJI_PROJECTS_SHA256
    ):
        raise ValueError("GT scope is not the pinned V6 score ledger")
    return tables, input_policy, set(facts), scope, truth, Reference(truth)


def write(path, payload):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as out:
        write_json(out, payload)
    temporary.replace(path)


def series_delta(clips, old, new):
    changes = [
        {
            "clip_id": clip["clip_id"],
            "split": clip["split"],
            "before": old.get(clip["id"]),
            "after": new.get(clip["id"]),
        }
        for clip in clips
        if old.get(clip["id"]) != new.get(clip["id"])
    ]
    return {
        "changed_clips_by_split": {
            split: sum(row["split"] == split for row in changes) for split in SPLITS
        },
        "changes": [row for row in changes if row["split"] != "test"],
    }


class ReviewedReplay:
    def __init__(self, args, tables, input_policy):
        self.tables = tables
        self.input_policy = input_policy
        [run] = tables["match_sequence_runs"]
        condition = run["settings"]["identity"]
        self.expected_sha = run["result_sha256"]
        self.rules = run["settings"]["sequence_rules"]
        self.terminal = run["settings"]["terminal_mode"]
        self.native = read_meiji_observations(
            args.meiji_root,
            boundaries=run["settings"]["boundaries"],
            opening="unknown",
            identity=condition,
        )
        self.players = load_player_evidence(
            args.players,
            PLAYER_PINS[condition],
            self.native.match,
            dataset=self.native.release.dataset_id,
            video=self.native.release.video_id,
            manifest=self.native.release.manifest_sha256,
            sums=self.native.release.sha256sums_sha256,
            condition=condition,
        )
        self.match, opening = first_server_as_a(
            self.native.match, sequence_rules=self.rules
        )
        if asdict(opening) != run["settings"]["opening_evidence"]:
            raise ValueError("Replay changed the fixed opening")
        self.timed = {
            clip.clip_id: resolve_clip_timing(clip) for clip in self.match.clips
        }
        self.clips = {clip["clip_id"]: clip for clip in tables["clips"]}
        self.roster = baseline.opening_roster(self.match)
        self.benchmark = IdentityBenchmark.load(
            args.meiji_root / "benchmarks/multiview-v6", V6_MANIFEST
        )
        root = Path.cwd()
        resolver = PathResolver(
            RuntimePathRoots(
                project_root=root,
                data_root=args.data_root.resolve(),
                checkpoint_root=root,
                artifact_root=root,
                output_root=root,
                cache_root=root,
                external_asset_root=root,
            )
        )
        self.ledger = read_scores(
            self.native.release,
            (args.meiji_root / "projects.json").resolve(),
            resolver,
            projects_sha256=MEIJI_PROJECTS_SHA256,
        )
        gt_path = args.meiji_root / "point_outcome_gt/terminal_cause_gt.v2.json"
        parsed = parse_ground_truth(
            gt_path.read_bytes(),
            gt_path.name,
            (scored_clip_timeline(clip) for clip in self.ledger.clips),
            accepted_versions=(2,),
            check_score_binding=False,
        )
        if (
            parsed.reference.sha256 != TERMINAL_GT_V2_SHA256
            or parsed.projects_sha256 != MEIJI_PROJECTS_SHA256
            or parsed.annotation_manifest_sha256 != MEIJI_V4_MANIFEST_SHA256
        ):
            raise ValueError("Reviewed GT v2 input pin mismatch")
        self.gt = parsed.reference
