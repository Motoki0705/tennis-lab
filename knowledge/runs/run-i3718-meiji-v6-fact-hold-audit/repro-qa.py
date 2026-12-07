"""Reproduce the V6 DB-QA counts through the pinned generator and parser."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.tasks.event_vlm.db_qa.__main__ import _cmd_generate, _cmd_snapshot, build_parser
from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_V2_SHA256

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
snapshot = str(args.output / "snapshot.json")
qa_parser = build_parser()
_cmd_snapshot(qa_parser.parse_args([
    "snapshot", "--ingest-run-id", "1", "--docker-container", "tennis-lab-3714-v6",
    "--db-user", "tennis_web_reader", "--db-name", "tennis_web_dev", "--output", snapshot,
]))
_cmd_generate(qa_parser.parse_args([
    "generate", "--snapshot", snapshot, "--output", str(args.output / "qa"),
    "--gt-release-sha256", TERMINAL_GT_V2_SHA256,
]))
