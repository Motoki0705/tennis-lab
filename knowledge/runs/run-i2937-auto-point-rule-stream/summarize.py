"""Reduce the #2937 stored evaluations and the cell comparison to metrics.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

GROUPS = ("train", "val", "test", "overall")


def _rate(row: dict[str, Any]) -> dict[str, Any]:
    keys = ("reference_count", "decided", "correct", "wrong")
    return {key: row[key] for key in keys}


def _components(report: dict[str, Any], group: str) -> dict[str, Any]:
    part = report["components"][group]
    serves = part["serve_attempts"]
    bounds = part["boundaries"]
    return {
        "points": part["point_count"],
        "points_per_clip": bounds["points_per_clip"],
        "opening_serve_detected": bounds["opening_serve"]["detected"],
        "opening_serve_reference": bounds["opening_serve"]["reference_count"],
        "opening_serve_abs_error_frames": bounds["opening_serve"]["absolute_error_frames"],
        "reference_terminal_inside_point": bounds["reference_terminal_inside_point"],
        "serve_attempts": {
            key: serves[key]
            for key in ("reference_count", "predicted_count", "matched", "recall", "precision")
        },
        "serve_number": _rate(serves["serve_number"]),
        "serve_result": _rate(serves["result"]),
        "serve_result_by_label": {
            label: {k: row[k] for k in ("support", "tp", "fp", "fn")}
            for label, row in serves["result_by_label"].items()
        },
        "serve_result_by_reference_basis": {
            basis: _rate(row) for basis, row in serves["result_by_reference_basis"].items()
        },
        "fault_cause": _rate(serves["fault_cause"]),
        "server_side": _rate(part["server_side"]),
        "server_team": part["teams"]["server_team"],
        "winner_team": part["teams"]["winner_team"],
    }


def _outcome(report: dict[str, Any], group: str) -> dict[str, Any]:
    part = report["point_outcome"][group]
    terminal = part["terminal_time"]
    return {
        "winner_side": _rate(part["winner_side"]),
        "cause": _rate(part["cause"]),
        "cause_macro_f1": part["cause_macro_f1"],
        "terminal_abs_error_frames": terminal["absolute_error_frames"],
        "terminal_paired": terminal["paired_count"],
        "hold_reasons": part["hold_reasons"],
    }


def main(oracle: str, observed: str, comparison: str) -> None:
    exact = json.loads(Path(oracle).read_text())
    segmented = json.loads(Path(observed).read_text())
    cells = json.loads(Path(comparison).read_text())
    result = {
        "estimator": exact["point_inference"]["settings"]["estimator_version"],
        "inference_version": exact["point_inference"]["settings"]["inference_version"],
        "serve_match_window_s": exact["serve_match_window_s"],
        "oracle_clip": {
            group: {"components": _components(exact, group), "outcome": _outcome(exact, group)}
            for group in GROUPS
        },
        "observed": {
            group: {"components": _components(segmented, group), "outcome": _outcome(segmented, group)}
            for group in GROUPS
        },
        "chain_match_complete": exact["chain_match_complete"],
        "cells": cells["counts"],
        "c2_to_oracle": cells["c2_to_oracle"],
        "c2_to_observed": cells["c2_to_observed"],
        "oracle_to_observed": cells["oracle_to_observed"],
    }
    json.dump(result, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
