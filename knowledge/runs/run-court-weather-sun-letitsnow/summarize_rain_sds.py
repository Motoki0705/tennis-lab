"""Extract the third rain update's diagnostic without treating it as training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def summarize(
    lines: list[str], baseline: list[dict[str, Any]], trainer_exit: int
) -> dict[str, Any]:
    events = [json.loads(line) for line in lines if line.startswith('{"event": "sds_')]
    updates = [row for row in events if row["event"] == "sds_update"]
    start = next((row for row in events if row["event"] == "sds_trace_start"), None)
    tensors = [row for row in events if row["event"] == "sds_tensor"]
    if any(row["step"] != 3 for row in tensors) or [
        row["sequence"] for row in tensors
    ] != list(range(1, len(tensors) + 1)):
        raise ValueError("Unexpected or incomplete rain trace order")
    prefix_fields = ("step", "view", "clip_start")
    replayed_prefix = len(updates) >= 2 and [
        tuple(row[k] for k in prefix_fields) for row in updates[:2]
    ] == [tuple(row[k] for k in prefix_fields) for row in baseline]
    gradient = next(
        (row for row in tensors if row["name"] == "renderer.rgb_gradient"), None
    )
    first_nonfinite = next(
        (row for row in tensors if row["state"] == "nonfinite"), None
    )
    outcome = "incomplete"
    if replayed_prefix and start and gradient and start["step"] == 3:
        if trainer_exit == 0 and len(updates) == 3 and gradient["state"] == "finite":
            outcome = "not_reproduced"
        if (
            trainer_exit != 0
            and len(updates) == 2
            and gradient["state"] in {"missing", "all_zero", "nonfinite"}
            and any(
                "Missing, all-zero or nonfinite Video-SDS RGB gradient" in s
                for s in lines
            )
        ):
            outcome = "reproduced"
    return {
        "outcome": outcome,
        "trainer_exit": trainer_exit,
        "replayed_prefix": replayed_prefix,
        "updates": updates,
        "trace_start": start,
        "observed_tensor_count": len(tensors),
        "rgb_gradient": gradient,
        "first_nonfinite": first_nonfinite,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("trainer_exit", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = summarize(
        args.log.read_text().splitlines(),
        json.loads(args.baseline.read_text())["events"],
        args.trainer_exit,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return int(result["outcome"] == "incomplete")


if __name__ == "__main__":
    raise SystemExit(main())
