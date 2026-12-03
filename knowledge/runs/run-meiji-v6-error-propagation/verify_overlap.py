"""Check C17's historical B measurements against the first C22 conditions."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any

from audit_persisted import reference_points, score_points, stored_points
from pilot import RUN as PILOT
from pilot import Condition
from sqlalchemy import Engine
from verify_b_results import (
    SECTIONS,
    canonical,
    first_difference,
    normalize,
    score_by_case,
)

from src.tennis_scene.analytics.comparison.report import compare_cells
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.point_outcome.auto_point import BOUNDARY_KINDS
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy


class OverlapCheck:
    def __init__(
        self, control_directory: Path, settings: dict[str, Any], receipt: dict[str, Any]
    ):
        reference_engine = analytics_engine(os.environ["C22_REFERENCE_DATABASE_URL"])
        policy = OutcomeGtPolicy.from_json(settings["terminal_gt_policy"])
        if policy is None:
            raise ValueError(
                "The frozen C14 point reference requires an explicit policy"
            )
        try:
            with reference_engine.connect().execution_options(
                postgresql_readonly=True,
                isolation_level="REPEATABLE READ",
            ) as reference:
                self.points = reference_points(
                    reference,
                    control_directory,
                    policy,
                    settings["projects_sha256"],
                )
        finally:
            reference_engine.dispose()
        self.archived = receipt["archive"]["raw_results_sha256"]
        self.sections = json.loads((PILOT / "b-invariance.json").read_bytes())
        self.scores = score_by_case(PILOT / "misconfirmation.csv")
        self.archive_dir = Path(os.environ["C22_C17_ARCHIVE"])

    def verify(
        self,
        case: Condition,
        document: dict[str, Any],
        control: dict[str, Any],
        engine: Engine,
    ) -> dict[str, Any]:
        filename = f"{case.label}.json"
        raw = (self.archive_dir / filename).read_bytes()
        if sha256(raw).hexdigest() != self.archived[filename]:
            raise ValueError(f"C17 archive changed after its start check: {filename}")
        archived = json.loads(raw)
        comparable = dict(
            document,
            comparison={
                boundary: compare_cells(
                    {"control": control[boundary], "condition": index}
                )
                for boundary, index in document["indexes"].items()
            },
        )

        signatures = {}
        for field in SECTIONS:
            new_value = normalize(comparable[field])
            signatures[field] = sha256(canonical(new_value).encode()).hexdigest()
            if signatures[field] != self.sections[filename][field]:
                where = ".".join(
                    first_difference(normalize(archived[field]), new_value)
                )
                raise ValueError(f"C17 B parity failed: {case.label} {field} {where}")

        boundary_scores = {}
        with engine.connect().execution_options(
            postgresql_readonly=True,
            isolation_level="REPEATABLE READ",
        ) as connection:
            for boundary in BOUNDARY_KINDS:
                points, _ = stored_points(connection, document, boundary, self.points)
                score, _ = score_points(boundary, self.points, points)
                fields = {
                    **asdict(case),
                    "boundary": boundary,
                    **score,
                }
                values = {
                    key: "" if value is None else str(value)
                    for key, value in fields.items()
                }
                expected = self.scores[
                    case.axis, values["strength"], values["seed"], boundary
                ]
                if values != expected:
                    where = ".".join(first_difference(expected, values))
                    raise ValueError(
                        f"C17 B scoring parity failed: {case.label} {boundary} {where}"
                    )
                boundary_scores[boundary] = score

        return {
            "canonical_sha256": signatures,
            "archived_sha256": self.archived[filename],
            "scores": boundary_scores,
        }
