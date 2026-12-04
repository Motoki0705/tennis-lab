"""Load the pinned development plan and its intersection with C17."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from typing import Any

from pilot import AXES, Condition
from pilot import RUN as PILOT

RUN = Path(__file__).resolve().parent
PREREG = "knowledge/runs/run-i3105-error-propagation-prereg/preregistration.md"


@dataclass(frozen=True, slots=True)
class Plan:
    settings: dict[str, Any]
    sha256: str
    overlap: tuple[Condition, ...]
    remaining: tuple[Condition, ...]

    @property
    def development(self) -> tuple[Condition, ...]:
        return self.overlap + self.remaining


def read_plan() -> Plan:
    raw = (RUN / "conditions.json").read_bytes()
    settings = json.loads(raw)
    seeds, levels = settings["seeds"], settings["levels"]
    if (
        settings["schema"] != "meiji_v6_error_propagation.v1"
        or seeds != [42, 43, 44]
        or tuple(levels) != AXES
        or any(
            len(values) != 4 or values != sorted(set(values))
            for values in levels.values()
        )
        or settings["development_split_counts"] != {"train": 47, "val": 11}
        or settings["confirmation_split_counts"] != {"train": 47, "val": 11, "test": 11}
        or settings["boundary_kinds"] != ["oracle_clip", "observed"]
        or settings["primary_boundary"] != "observed"
        or settings["e1_population"] != "stage"
        or (
            settings["max_wall_seconds"],
            settings["max_database_bytes"],
            settings["max_conditions"],
        )
        != (10800, 4 * 1024**3, 138)
    ):
        raise ValueError("Invalid C22 preregistered plan")
    amended = check_output(["git", "show", f"{settings['prereg_commit']}:{PREREG}"])
    if sha256(amended).hexdigest() != settings["prereg_sha256"]:
        raise ValueError("The E1 amendment differs from the pinned preregistration")

    controls = tuple(
        Condition(axis, 0.0, seed)
        for axis in ("B-control", "E-control")
        for seed in seeds
    )
    cases = controls + tuple(
        Condition(axis, strength, seed)
        for axis, strengths in levels.items()
        for strength in strengths
        for seed in seeds
    )
    pilot = json.loads((PILOT / "conditions.json").read_bytes())
    overlap = tuple(
        case
        for case in cases
        if case.axis == "B-control"
        or (
            case.axis in ("B1", "B2", "B4", "B5")
            and case.strength in pilot["levels"][case.axis]
            and case.seed in pilot["intervention_seeds"]
        )
    )
    if (
        len(cases) != 90
        or len({case.label for case in cases}) != 90
        or len(overlap) != 11
    ):
        raise ValueError(
            "Expected 90 development conditions, beginning with 11 C17 overlaps"
        )
    return Plan(
        settings,
        sha256(raw).hexdigest(),
        overlap,
        tuple(case for case in cases if case not in overlap),
    )


def describe_plan(plan: Plan) -> dict[str, Any]:
    return {
        "settings": plan.settings,
        "conditions_sha256": plan.sha256,
        "development_order": [asdict(case) for case in plan.development],
        "c17_overlap_order": [case.label for case in plan.overlap],
    }
