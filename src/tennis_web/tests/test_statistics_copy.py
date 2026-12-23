"""Keep the frontend copy in step with saved analytics and Web reason codes."""

import ast
import json
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import get_args

from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS
from src.tennis_scene.analytics.point_outcome.auto_score import (
    _SCORE_STOP_BY_POINT_HOLD,
)
from src.tennis_scene.analytics.point_outcome.scoring import PointStatus
from src.tennis_scene.analytics.statistics import aggregate_statistics
from src.tennis_scene.analytics.statistics_confirmation import (
    OUTCOME_DEPENDENT_EXCLUSIONS,
)
from src.tennis_scene.analytics.statistics_outcome_gt import GT_POLICY_REASONS
from src.tennis_scene.human_annotation.project import ScoreStatus
from src.tennis_web.backend.snapshots import SavedGeneration, metric_cells
from src.utils.paths import PROJECT_ROOT
from tests.support.tennis_scene.analytics_statistics import MatchFixture

WEB = PROJECT_ROOT / "src/tennis_web"
ANALYTICS = PROJECT_ROOT / "src/tennis_scene/analytics"
COPY = WEB / "frontend/src/lib/contract/statistics-ja.json"
JAPANESE = re.compile(r"[ぁ-んァ-ン一-龯]")
CODE = re.compile(r"[a-z][a-z0-9_]*")
# Helpers found by name: the position of the reason in a call, and the functions
# that return one.
REASON_ARGUMENTS = {
    "unknown_unit": 1,
    "excluded_unit": 1,
    "geometry_unresolved": 1,
    "ContactZoneEvidence": 1,
    "Fact": 1,
    "Moment": 2,
    "_missing": 0,
}
REASON_FUNCTIONS = {"_missing_bin", "_point_contact_coverage"}


def _is_reason_field(name: str) -> bool:
    return name in {"hold", "excluded", "exclusion"} or name.endswith(
        ("reason", "_hold")
    )


def _reason_expressions(tree: ast.Module) -> Iterator[ast.expr]:
    """Find literals assigned to a reason or returned by a reason-producing helper."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            index = REASON_ARGUMENTS.get(node.func.id)
            if index is not None and len(node.args) > index:
                yield node.args[index]
        if isinstance(node, ast.keyword) and node.arg and _is_reason_field(node.arg):
            yield node.value
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if (
                    isinstance(key, ast.Constant)
                    and isinstance(key.value, str)
                    and _is_reason_field(key.value)
                ):
                    yield value
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(
                isinstance(target, ast.Name) and _is_reason_field(target.id)
                for target in targets
            ):
                yield node.value
        if isinstance(node, ast.FunctionDef) and (
            _is_reason_field(node.name) or node.name in REASON_FUNCTIONS
        ):
            for child in ast.walk(node):
                if isinstance(child, ast.Return) and child.value is not None:
                    yield child.value


def _literal_codes(node: ast.expr, constants: dict[str, str]) -> Iterator[str]:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and CODE.fullmatch(node.value)
    ):
        yield node.value
    if isinstance(node, ast.Name) and node.id in constants:
        yield constants[node.id]
    if isinstance(node, ast.IfExp):
        yield from _literal_codes(node.body, constants)
        yield from _literal_codes(node.orelse, constants)
    if isinstance(node, ast.BoolOp):
        for value in node.values:
            yield from _literal_codes(value, constants)


def _reason_sources() -> list[ast.Module]:
    # The UI consumes projected reasons, including pass-through GT and score holds.
    # The API browser test also checks values retrieved from an actual match generation.
    paths = [
        *ANALYTICS.glob("statistics*.py"),
        *(
            ANALYTICS / name
            for name in (
                "serve_analysis.py",
                "shot_analysis.py",
                "positioning.py",
                "sequence_outcomes.py",
                "identity/attribution.py",
                "identity/pairs.py",
                "ingest/auto_store.py",
                "point_outcome/auto_score.py",
                "point_outcome/scoring.py",
                "point_outcome/score_candidates.py",
                "point_outcome/sequence/projection.py",
                "point_outcome/sequence_settings.py",
            )
        ),
        WEB / "backend/snapshots.py",
    ]
    return [ast.parse(path.read_text(encoding="utf-8")) for path in paths]


def _produced_reason_codes(trees: list[ast.Module]) -> set[str]:
    constants = {
        node.targets[0].id: node.value.value
        for tree in trees
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        and CODE.fullmatch(node.value.value)
    }
    return {
        *GT_POLICY_REASONS,
        *OUTCOME_DEPENDENT_EXCLUSIONS,
        *(code for code in _SCORE_STOP_BY_POINT_HOLD if code is not None),
        *(status for status in get_args(PointStatus) if status != "point"),
        *(
            code
            for tree in trees
            for expr in _reason_expressions(tree)
            for code in _literal_codes(expr, constants)
        ),
    }


def test_every_analytics_metric_has_distinct_japanese_copy() -> None:
    metrics = json.loads(COPY.read_text(encoding="utf-8"))["metrics"]
    assert set(metrics) == METRIC_DEFINITIONS.keys()
    assert len({item["label"] for item in metrics.values()}) == len(metrics)
    assert all(
        JAPANESE.search(item[key])
        for item in metrics.values()
        for key in ("label", "description")
    )


def test_every_known_statistics_reason_has_japanese_copy() -> None:
    trees = _reason_sources()
    nodes = [node for tree in trees for node in ast.walk(tree)]
    called = {
        node.func.id
        for node in nodes
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    defined = {node.name for node in nodes if isinstance(node, ast.FunctionDef)}
    # A renamed helper would silently take its reasons out of this check.
    assert REASON_ARGUMENTS.keys() - called == set()
    assert REASON_FUNCTIONS - defined == set()

    reasons = json.loads(COPY.read_text(encoding="utf-8"))["reasons"]
    assert _produced_reason_codes(trees) - reasons.keys() == set()
    assert all(JAPANESE.search(label) for label in reasons.values())


def _unavailable_win_rate_reasons(
    fixture: MatchFixture, policy: InputPolicy
) -> set[str]:
    generation_id = "a" * 64
    _, cells = aggregate_statistics(
        fixture.tables, generation=generation_id, input_policy=policy
    )
    generation = SavedGeneration(
        generation_id,
        datetime(2026, 12, 6, tzinfo=UTC),
        policy,
        None,
        [
            {"id": index, **cell.record.to_record()}
            for index, cell in enumerate(cells, start=1)
            if cell.record.metric_id == "point.win_rate"
        ],
    )
    projected = metric_cells(generation)
    assert len(projected) == 2
    assert {cell.side for cell in projected} == {"A", "B"}
    reasons = []
    for cell in projected:
        assert cell.condition is None
        assert cell.value.kind == "unavailable"
        reasons.append(set(cell.value.reason.split(", ")))
    assert reasons[0] == reasons[1]
    return reasons[0]


def test_generated_clip_score_reasons_have_japanese_copy() -> None:
    # Clips without a saved point project their Human Annotation score status into the API.
    fixture = MatchFixture()
    statuses = get_args(ScoreStatus)
    for status in statuses:
        fixture.clip(status=status)
    fixture.clip()["metadata_json"]["human_annotation_score"] = None

    codes = _unavailable_win_rate_reasons(fixture, InputPolicy.for_mode("gt"))
    assert len(codes) == len(statuses) + 1
    assert {"score_missing", "score_multiple_points", "score_not_point"} <= codes
    reasons = json.loads(COPY.read_text(encoding="utf-8"))["reasons"]
    assert codes - reasons.keys() == set()


def test_projected_point_inference_reasons_have_japanese_copy() -> None:
    fixture = MatchFixture()
    for reason in (
        "point_inference_requires_rule_stream",
        "no_point_segment_detected",
        None,
    ):
        metadata = fixture.clip()["metadata_json"]
        del metadata["human_annotation_score"]
        metadata.update(scene_assembly={}, point_inference={"missing_reason": reason})
    metadata = fixture.clip()["metadata_json"]
    del metadata["human_annotation_score"]
    metadata["scene_assembly"] = {}

    codes = _unavailable_win_rate_reasons(
        fixture, InputPolicy.for_mode("auto", event_source="rule")
    )
    assert codes == {
        "no_point_segment_detected",
        "outside_inferred_points",
        "point_inference_requires_rule_stream",
        "point_inference_unavailable",
    }
    reasons = json.loads(COPY.read_text(encoding="utf-8"))["reasons"]
    assert codes - reasons.keys() == set()
