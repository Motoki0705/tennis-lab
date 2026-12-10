"""Check the immutable 3-clip publication using two dedicated analytics databases."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import monotonic

from src.tennis_scene.analytics.match_build.database import Database, DatabaseSpec, remove_database
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.point_outcomes import read_match_point_outcomes, review_input_sha256


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def digest_inputs(root: Path) -> dict:
    return {
        name: digest(root / name)
        for name in ("manifest.json", "SHA256SUMS", "human_annotation/point_outcome_review.json", "human_annotation/score.json")
    }


def run(command: list, job: Path, expected: int) -> tuple[dict, float]:
    start = monotonic()
    with job.with_suffix(".stdout").open("w") as out, job.with_suffix(".stderr").open("w") as err:
        result = subprocess.run(command, stdout=out, stderr=err, timeout=300, check=False)
    seconds = round(monotonic() - start, 3)
    print(f"{job.name}: exit={result.returncode} seconds={seconds}", flush=True)
    if result.returncode != expected:
        message = job.with_suffix(".stderr").read_text()[-2600:]
        print(re.sub(r"(?<![\w/])/(?:[^\s'\x22:]+)", "<path>", message), flush=True)
        raise ValueError(f"Expected {expected} for {job.name}, observed {result.returncode}")
    answer = read(job.with_suffix(".stdout"))
    print(json.dumps(answer, sort_keys=True), flush=True)
    return answer, seconds


def assert_absent(record: dict) -> None:
    for kind in ("container", "volume"):
        result = subprocess.run(["docker", kind, "inspect", record[kind]], capture_output=True, text=True)
        if not result.returncode or "no such" not in result.stderr.lower():
            raise ValueError(f"The dedicated {kind} was not removed")


def stages(directory: Path) -> dict:
    return {
        stage: {
            key: value
            for key, value in record.items()
            if key in ("status", "seconds", "sha256", "reason", "resume")
        }
        for stage, record in read(directory / "progress.json")["stages"].items()
    }


def resolution_report(db: Database) -> dict:
    return json.loads(db.psql(
        "-Atq", input_text="""
SELECT jsonb_build_object(
    'migration', (SELECT version_num FROM alembic_version),
    'nullable_winner_fields', (
        SELECT count(*) FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = 'point_outcome_gt_labels'
            AND column_name IN ('winner_team', 'winner_side') AND is_nullable = 'YES'
    ),
    'points', (SELECT count(*) FROM points),
    'reference_outcomes', (SELECT count(*) FROM point_outcome_gt_labels),
    'point_projection', coalesce((
        SELECT jsonb_agg(jsonb_build_object(
            'clip_id', clips.clip_id, 'split', clips.split,
            'has_point', s.point_id IS NOT NULL, 'same_point', s.evidence->'same_point',
            'hold_reason', s.evidence->'hold_reason', 'anchor_frame', s.anchor_frame,
            'winner_hold_reason', s.facts#>'{winner_team,hold_reason}',
            'winner_confirmed', s.facts#>'{winner_team,confirmed}'
        ) ORDER BY clips.clip_id)
        FROM match_sequence_points AS s JOIN clips ON clips.id = s.clip_id
    ), '[]'::jsonb),
    'shots', (SELECT count(*) FROM shot_hitter_estimates),
    'geometry', (SELECT count(*) FROM shot_geometry_features),
    'identities', (SELECT count(*) FROM player_identity_maps),
    'contacts_resolved', (SELECT count(*) FROM shot_hitter_estimates WHERE resolution_status = 'resolved'),
    'hitter_rejections', coalesce((
        SELECT jsonb_object_agg(reason, total)
        FROM (SELECT rejection_reason AS reason, count(*) AS total FROM shot_hitter_estimates
            WHERE rejection_reason IS NOT NULL GROUP BY rejection_reason) AS reasons
    ), '{}'::jsonb)
);
"""
    ))


def main() -> None:
    match = Path(sys.argv[1]).resolve(strict=True)
    work = Path(sys.argv[2]).resolve()
    work.mkdir()
    recorded = digest_inputs(match)
    assert recorded["manifest.json"] == "b6a76bb38d799e35e2c32194d606df947f5c7d4972333670bcb72799771e74c2"
    prior = read_match_point_outcomes(MatchLayout(Path("data/tennis_multiview/matches/match_001").resolve()))
    generated = read_match_point_outcomes(MatchLayout(match))
    inputs_before = digest_inputs(Path("data/tennis_multiview/matches/match_001"))
    keys = sorted(generated.points)
    assert len(keys) == 3 and not generated.review.rounds
    evidence = []
    for key in keys:
        old, new = prior.points[key], generated.points[key]
        old_input = review_input_sha256(prior.drafts[key], prior.annotation_digests()[key])
        new_input = review_input_sha256(generated.drafts[key], generated.annotation_digests()[key])
        evidence.append({
            "clip_id": key, "review_source": old["provenance"],
            "same_point_key": old.get("match_point_key") == new.get("match_point_key"),
            "same_review_input": old_input == new_input,
        })
    assert all(not row["same_review_input"] for row in evidence)
    source_state = read(match.parent / ".match_001-build" / "progress.json")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    root = work / "statistics"
    reviewed, annotated = (root / mode for mode in ("reviewed_sequence", "annotated_sequence"))
    base = [sys.executable, "-m", "src.tennis_scene.analytics", "match-build", "run",
            match, "--output", root, "--strict"]
    command = [*base, "--mode", "annotated_sequence", "--database", "keep"]
    try:
        wait, reviewed_seconds = run([*base, "--database", "cleanup"], work / "review-wait", 3)
        assert wait["status"] == "waiting_for_input" and wait["stage"] == "outcome-gt"
        assert "clip_033: score chain or server order" in wait["reason"]
        assert "Human Annotation" in wait["resume"] and "new statistics output" in wait["resume"]
        assert not (reviewed / "statistics.json").exists()
        assert not (reviewed / "outcome-gt.json").exists()
        audit = read(reviewed / "ingest-audit.json")
        assert audit["reason_code"] == "human_score_chain_mismatch"
        assert audit["manifest_sha256"] == recorded["manifest.json"]
        reviewed_stages = stages(reviewed)
        assert all(reviewed_stages[stage]["status"] == "complete" for stage in
                   ("ingest-audit", "upgrade", "schema", "ingest", "hitter", "geometry", "identity"))
        assert reviewed_stages["outcome-gt"]["status"] == "waiting_for_input"
        assert reviewed_stages["statistics"]["status"] == "not_run"
        assert_absent(read(reviewed / "database.json"))

        completed, annotated_seconds = run(command, work / "annotated", 0)
        assert completed["status"] == "complete"
        stats = read(annotated / "statistics.json")
        assert stats["mode"] == "annotated_sequence" and stats["outcome_gt_policy"] is None
        assert stats["fact_policy_selection"] == "strict" and stats["fact_policy_sha256"] is None
        assert stats["clips_by_split"] == {"test": 3}
        assert read(annotated / "ingest-audit.json") == audit
        annotated_stages = stages(annotated)
        assert annotated_stages["outcome-gt"]["status"] == "not_run"
        assert annotated_stages["statistics"]["status"] == "complete"
        db_record = read(annotated / "database.json")
        assert db_record["state"] == "kept"
        db = Database(DatabaseSpec(db_record["container"], db_record["volume"], db_record["owner"], db_record["instance"]),
                      db_record["container_id"], db_record["port"])
        resolution = resolution_report(db)
        assert resolution["migration"] == "0018_nullable_gt_winner"
        assert resolution["nullable_winner_fields"] == 2
        assert resolution["reference_outcomes"] == 0
        status = stats["cell_status_counts"]
        print(json.dumps({"availability": status, **resolution}, sort_keys=True), flush=True)
        db_receipt = digest(annotated / "database.json")
        same, reused_seconds = run(command, work / "annotated-reuse", 0)
        assert same == completed and digest(annotated / "database.json") == db_receipt
        report = {
            "head": head, "reconstruction_head": source_state["identity"]["code"][0],
            "source_manifest": recorded["manifest.json"], "source_checksums": recorded["SHA256SUMS"],
            "clip_count": stats["clip_count"], "evidence_review_input": evidence,
            "reviewed": {
                **wait, "seconds": reviewed_seconds, "stages": reviewed_stages,
                "reason_code": audit["reason_code"],
                "ingest_audit_sha256": digest(reviewed / "ingest-audit.json"),
            },
            "annotated": {
                **completed, "cell_status_counts": status, "seconds": annotated_seconds, "reused_seconds": reused_seconds,
                "statistics_sha256": digest(annotated / "statistics.json"), **resolution,
                "stages": annotated_stages,
                "sequence_hold": read(annotated / "ingest.json").get("hold_reason"),
                "positioning_reference": stats["outcome_gt_policy"],
                "clips_by_split": stats["clips_by_split"],
            },
        }
        (work / "result.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    finally:
        path = annotated / "database.json"
        if path.is_file():
            record = read(path)
            if record["state"] == "kept":
                spec = DatabaseSpec(record["container"], record["volume"], record["owner"], record["instance"])
                remove_database(spec)
                shutil.rmtree(annotated / f"pgdata-{spec.instance}")
            assert_absent(record)
        assert recorded == digest_inputs(match)
        assert inputs_before == digest_inputs(Path("data/tennis_multiview/matches/match_001"))
    print("Both published matches retain their pinned inputs. Dedicated resources were removed.", flush=True)


if __name__ == "__main__":
    main()
