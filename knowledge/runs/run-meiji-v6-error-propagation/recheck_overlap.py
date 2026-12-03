"""Recheck the 11 saved C17/C22 conditions with the reviewed comparator."""

from __future__ import annotations

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from plan import read_plan
from replay import read_approval
from verify_overlap import OverlapCheck

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.utils.io import write_json_atomic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = read_plan()
    _, archive = read_approval(args.work, plan)
    proof_path = args.work / "c17-overlap.json"
    raw_proof = proof_path.read_bytes()
    original = json.loads(raw_proof)
    if original["conditions"].keys() != {case.label for case in plan.overlap}:
        raise ValueError(
            "The original C22 overlap does not cover the 11 planned conditions"
        )
    documents = {}
    for case in plan.overlap:
        raw = (args.work / "development" / f"{case.label}.json").read_bytes()
        if (
            sha256(raw).hexdigest()
            != original["conditions"][case.label]["result_sha256"]
        ):
            raise ValueError(f"The saved C22 overlap condition differs: {case.label}")
        documents[case.label] = json.loads(raw)
    control = documents["B-control-0-s42"]
    engine = analytics_engine(os.environ["C22_DEVELOPMENT_DATABASE_URL"])
    check = OverlapCheck(args.work / "c14-control", plan.settings, archive)
    passed = {}
    report = {
        "original_proof_sha256": sha256(raw_proof).hexdigest(),
        "implementation_head": check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "comparator_sha256": sha256(
            (Path(__file__).parent / "verify_overlap.py").read_bytes()
        ).hexdigest(),
        "passed": passed,
    }
    try:
        for case in plan.overlap:
            try:
                values = check.verify(case, documents[case.label], control, engine)
            except ValueError as error:
                write_json_atomic(
                    args.output,
                    {
                        **report,
                        "status": "mismatch",
                        "condition": case.label,
                        "detail": str(error),
                    },
                )
                raise
            passed[case.label] = {
                key: values[key]
                for key in (
                    "archived_sha256",
                    "canonical_sha256",
                    "stream_evidence_sha256",
                )
            }
            print(f"{case.label}: archived and saved C5 evidence match", flush=True)
    finally:
        check.close()
        engine.dispose()
    write_json_atomic(
        args.output, {**report, "status": "passed", "boundary_scopes": 22}
    )


if __name__ == "__main__":
    main()
