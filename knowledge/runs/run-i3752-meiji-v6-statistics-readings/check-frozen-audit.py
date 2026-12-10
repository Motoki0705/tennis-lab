"""Verify the frozen audit's input guards up to the reservation transaction."""

import argparse
import inspect
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import make_url

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.facts.test_scoring import TestScoringReceipt


class BeforeReservation(Exception):
    """The production guards passed and the transaction has not started."""


def read_only_url(url):
    return (
        make_url(url)
        .update_query_dict({"options": "-c default_transaction_read_only=on"})
        .render_as_string(hide_password=False)
    )


def check(mode):
    fixed = Path("knowledge/runs/run-i3737-meiji-v6-fact-hold-policy")
    policy_path = fixed / f"{mode}-policy.json"
    policy = FactPolicy.load(policy_path.read_bytes())
    inputs = policy.training_inputs
    gt = inputs["outcome_gt"]
    auto_url = read_only_url(os.environ["DATABASE_URL_AUTO_V6"])
    if mode == "reviewed_sequence":
        os.environ["DATABASE_URL"] = read_only_url(
            os.environ["DATABASE_URL_REVIEWED_V6"]
        )
        os.environ["FACTS_REFERENCE_DATABASE_URL"] = auto_url
    else:
        os.environ["DATABASE_URL"] = auto_url
        os.environ.pop("FACTS_REFERENCE_DATABASE_URL", None)

    root = Path(os.environ["DATA_ROOT"]).absolute()
    benchmark = root / "tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
    argv = [
        "analytics",
        "facts",
        "audit",
        "--match-context",
        str(policy.training_scope["match_context_id"]),
        "--owner-team",
        str(policy.training_scope["owner_team_id"]),
        "--reference-match-context",
        str(inputs["reference_match_context_id"]),
        "--benchmark",
        str(benchmark),
        "--data-root",
        str(root),
        "--manifest-sha256",
        inputs["ingest"]["benchmark_sha256"],
        "--terminal-gt-sha256",
        gt["gt_sha256"],
        "--terminal-gt-sources",
        ",".join(gt["sources"]),
        "--terminal-gt-min-confidence",
        gt["min_confidence"],
        "--hitter-reference",
        "knowledge/runs/run-i3276-meiji-v6-analytics/hitter-reference-v6.csv",
        "--hitter-reference-sha256",
        inputs["visual_hitter_sha256"],
        "--policy",
        str(policy_path),
        "--score-test",
        policy.sha256,
    ]
    reserve = TestScoringReceipt.reserve
    lines, first = inspect.getsourcelines(reserve)
    [write_line] = [
        first + index
        for index, line in enumerate(lines)
        if line.strip() == "with engine.begin() as connection:"
    ]

    def stop_before_reservation(cls, engine, *params):
        with engine.connect().execution_options(postgresql_readonly=True) as connection:
            assert (
                connection.exec_driver_sql("SHOW transaction_read_only").scalar_one()
                == "on"
            )

        def trace(frame, event, arg):
            if frame.f_code is reserve.__func__.__code__:
                if event == "line" and frame.f_lineno == write_line:
                    record = frame.f_locals["record"]
                    assert (
                        record["inputs"] == inputs
                        and record["scope"] == policy.training_scope
                    )
                    print(
                        json.dumps(
                            {
                                "mode": mode,
                                "policy_sha256": record["policy_sha256"],
                                "ledger_sha256": record["inputs"]["ledger_sha256"],
                                "scope": record["scope"],
                                "stopped": "before_engine_begin",
                            },
                            ensure_ascii=False,
                        )
                    )
                    raise BeforeReservation
                return trace
            return None

        previous = sys.gettrace()
        sys.settrace(trace)
        try:
            reserve(engine, *params)
        finally:
            sys.settrace(previous)
        raise AssertionError("Missing reservation boundary")

    with (
        patch.object(sys, "argv", argv),
        patch.object(
            TestScoringReceipt, "reserve", classmethod(stop_before_reservation)
        ),
    ):
        try:
            main()
        except BeforeReservation:
            return
    raise AssertionError("The audit did not reach the reservation input guards")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reviewed_sequence", "auto"))
    check(parser.parse_args().mode)
