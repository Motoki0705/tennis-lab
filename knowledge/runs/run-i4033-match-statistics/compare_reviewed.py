"""Compare the reviewed-only generation against the legacy Web build."""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import monotonic

from src.tennis_scene.analytics.match_build.database import Database, DatabaseSpec, remove_database, start_database


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def run(argv: list, stem: Path, env: dict, *, limit: int = 600) -> float:
    start = monotonic()
    with stem.with_suffix(".stdout").open("w") as stdout, stem.with_suffix(".stderr").open("w") as stderr:
        result = subprocess.run(argv, env=env, stdout=stdout, stderr=stderr, timeout=limit, check=False)
    elapsed = round(monotonic() - start, 3)
    print(f"{stem.name}: exit={result.returncode} seconds={elapsed}", flush=True)
    if result.returncode:
        print(re.sub(r"(?<![\w/])/(?:[^\s'\x22:]+)", "<path>", stem.with_suffix(".stderr").read_text()[-1800:]))
        result.check_returncode()
    return elapsed


def table_counts(db: Database) -> dict[str, int]:
    rows = db.psql("-Atqc", "SELECT schemaname || '.' || tablename FROM pg_tables WHERE schemaname='public' ORDER BY 1")
    result = {}
    for row in rows.splitlines():
        schema, table = row.split(".")
        if schema != "public" or not re.fullmatch(r"[a-z_]+", table):
            raise ValueError("Unexpected public table identity")
        result[row] = int(db.psql("-Atqc", f'SELECT count(*) FROM "{schema}"."{table}"'))
    return result


def remove(db: Database, data: Path) -> None:
    remove_database(db.spec)
    if data.exists():
        shutil.rmtree(data)


def main() -> None:
    work = Path(sys.argv[1]).resolve()
    work.mkdir()
    match = Path("data/tennis_multiview/matches/match_001")
    match_digests = {name: digest(match / name) for name in ("manifest.json", "SHA256SUMS")}
    assert match_digests["manifest.json"] == "d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d"
    code_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    legacy_head = "bcab635e12e22890027052c3a77a46418d8596e9"
    old = subprocess.check_output(["git", "show", f"{legacy_head}:src/tennis_web/deployment/build-match.sh"])
    old_location = b'cd "$(dirname "${BASH_SOURCE[0]}")/../../.."'
    assert old.count(old_location) == 1
    legacy = work / "legacy-build-match.sh"
    legacy.write_bytes(old.replace(old_location, b'cd "$(git rev-parse --show-toplevel)"'))
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    candidate_root = work / "managed"
    candidate = candidate_root / "reviewed_sequence"
    control = work / "control"
    baseline_id = secrets.token_hex(16)
    baseline_spec = DatabaseSpec(
        f"tennis-lab-i4033-control-{baseline_id[:12]}", f"tennis-lab-i4033-control-{baseline_id[:12]}-data",
        f"issue4033-{baseline_id}", baseline_id,
    )
    pgdata = work / "control-pgdata"
    cleanup_receipts = {}
    try:
        candidate_time = run(
            [sys.executable, "-m", "src.tennis_scene.analytics", "match-build", "run", match,
             "--output", candidate_root, "--database", "keep", "--derive-fact-policy"],
            work / "candidate", env,
        )
        record = read(candidate / "database.json")
        assert record["state"] == "kept"
        candidate_spec = DatabaseSpec(record["container"], record["volume"], record["owner"], record["instance"])
        candidate_db = Database(candidate_spec, record["container_id"], record["port"])
        policy = candidate / "fact-policy.json"
        baseline = start_database(baseline_spec, data=pgdata)
        baseline_env = {
            **env, "TENNIS_WEB_DB_CONTAINER": baseline_spec.container,
            "TENNIS_WEB_DB_OWNER": baseline_spec.owner, "TENNIS_WEB_DB_VOLUME": baseline_spec.volume,
            "TENNIS_WEB_DB_CONTAINER_ID": baseline.container_id, "TENNIS_WEB_DB_PORT": str(baseline.port),
            "TENNIS_ANALYTICS_EXPECTED_CLUSTER": baseline_id, "OUT": str(control), "FACT_POLICY": str(policy),
        }
        control_time = run(["bash", legacy, match], work / "control-build", baseline_env)
        managed_cells = read(candidate / "statistics.json")
        old_cells = read(control / "statistics.json")
        assert managed_cells["fact_policy_selection"] == "derive"
        assert managed_cells["fact_policy_sha256"] == digest(policy)
        left, right = table_counts(candidate_db), table_counts(baseline)
        (work / "table-counts.json").write_text(json.dumps({"candidate": left, "legacy": right}, sort_keys=True))
        assert left == right, sorted(key for key in left.keys() | right.keys() if left.get(key) != right.get(key))
        managed_cells.pop("fact_policy_selection")
        differing_fields = sorted(k for k in managed_cells.keys() | old_cells.keys() if managed_cells.get(k) != old_cells.get(k))
        if differing_fields:
            print({"differing_fields": differing_fields}, flush=True)
        assert managed_cells["metric_snapshots"] == old_cells["metric_snapshots"]
        assert managed_cells == old_cells
        summary = {
            "implementation_head": code_head, "legacy_shell_head": legacy_head,
            "legacy_shell_sha256": sha256(old).hexdigest(), "match": match_digests,
            "fact_policy_sha256": digest(policy), "tables": len(left), "rows": sum(left.values()),
            "cells": len(managed_cells["metric_snapshots"]), "clip_count": managed_cells["clip_count"],
            "candidate_seconds": candidate_time, "control_seconds": control_time,
            "candidate_statistics_sha256": digest(candidate / "statistics.json"),
            "control_statistics_sha256": digest(control / "statistics.json"),
        }
        (work / "comparison.json").write_text(json.dumps(summary, sort_keys=True) + "\n")
        print(json.dumps(summary, sort_keys=True), flush=True)
    finally:
        if (candidate / "database.json").is_file():
            record = read(candidate / "database.json")
            if record["state"] == "kept":
                candidate_spec = DatabaseSpec(record["container"], record["volume"], record["owner"], record["instance"])
                remove(Database(candidate_spec, record["container_id"], record["port"]), candidate / f"pgdata-{record['instance']}")
                cleanup_receipts["candidate"] = record
        if pgdata.is_dir():
            remove_database(baseline_spec)
            shutil.rmtree(pgdata)
            cleanup_receipts["legacy"] = {"container": baseline_spec.container, "volume": baseline_spec.volume}
        assert match_digests == {name: digest(match / name) for name in match_digests}
        (work / "cleanup-candidates.json").write_text(json.dumps(cleanup_receipts, sort_keys=True))
        for receipt in cleanup_receipts.values():
            for kind in ("container", "volume"):
                result = subprocess.run(["docker", kind, "inspect", receipt[kind]], capture_output=True, text=True)
                assert result.returncode and "no such" in result.stderr.lower(), receipt[kind]
        print("Dedicated parity resources removed; original match checksums unchanged.", flush=True)


if __name__ == "__main__":
    main()
