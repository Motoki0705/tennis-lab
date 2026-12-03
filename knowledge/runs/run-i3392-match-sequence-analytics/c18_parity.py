"""Compare one report from the integrated code with C18's fixed report."""

from __future__ import annotations

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from time import perf_counter

FROZEN = "78d885b9c7b4e7dddd285b1484d1919fca21004d"
RUN = Path("knowledge/runs/run-i3353-match-sequence")
PRIMARY = "final/observed-unknown-match_default.json"


def _stable_bytes(value: dict) -> bytes:
    normalize = run_path(str(RUN / "compare_reproduction.py"))["stable_report"]
    return json.dumps(
        normalize(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", type=Path, required=True)
    parser.add_argument("--recorded", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("The integrated C18 test report was already scored")
    pins = json.loads((RUN / "receipts-after-review.json").read_text())["files"][
        PRIMARY
    ]
    archive = args.recorded.read_bytes()
    if sha256(archive).hexdigest() != pins["sha256"]:
        raise ValueError("The C18 report does not match its fixed byte hash")
    reference = _stable_bytes(json.loads(archive))
    if sha256(reference).hexdigest() != pins["stable_sha256"]:
        raise ValueError(
            "The fixed C18 normalized report does not match its recorded hash"
        )
    selection = json.loads(
        subprocess.check_output(
            [
                "git",
                "show",
                f"{FROZEN}:{RUN / 'selection-after-review.json'}",
            ]
        )
    )
    frozen_tree = subprocess.check_output(
        [
            "git",
            "rev-parse",
            f"{FROZEN}:src/tennis_scene/analytics/point_outcome/sequence",
        ],
        text=True,
    ).strip()
    if selection["inference_tree"] != frozen_tree or (
        selection["player_weight"],
        selection["repair_weight"],
        selection["report_method"],
    ) != (0.5, 2.0, "connected_dp"):
        raise ValueError("Invalid frozen C18 condition")
    module = run_path(str(RUN / "compare.py"))
    run = module["run"]
    # The historical CLI enforces the original tree hash. Supply that already
    # verified selection to its comparison function with today's inference code.
    run.__globals__["_selection"] = lambda: selection
    condition = argparse.Namespace(
        scope="final",
        boundaries="observed",
        opening="unknown",
        identity="match_default",
        players=args.players,
    )
    start = perf_counter()
    budget = module["ConditionBudget"]()
    report = run(condition, budget)
    report["execution"] = budget.receipt()
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )
    actual = _stable_bytes(report)
    expected_fields, actual_fields = json.loads(reference), json.loads(actual)
    changed_sections = sorted(
        key
        for key in expected_fields.keys() | actual_fields.keys()
        if expected_fields.get(key) != actual_fields.get(key)
    )
    print(
        json.dumps(
            {
                "matches": reference == actual,
                "recorded_sha256": pins["sha256"],
                "stable_sha256": sha256(actual).hexdigest(),
                "expected_stable_sha256": pins["stable_sha256"],
                "changed_sections": changed_sections,
                "source_head": report["source_head"],
                "wall_seconds": perf_counter() - start,
                "test_scoring_runs": 1,
            },
            sort_keys=True,
            indent=2,
        )
    )
    return 0 if reference == actual else 42


if __name__ == "__main__":
    raise SystemExit(main())
