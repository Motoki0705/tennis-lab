"""Keep the frontend copy in step with saved analytics and Web reason codes."""

import ast
import json
import re
from collections.abc import Iterator

from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS
from src.tennis_scene.analytics.point_outcome.auto_score import (
    _SCORE_STOP_BY_POINT_HOLD,
)
from src.tennis_scene.analytics.statistics_confirmation import (
    OUTCOME_DEPENDENT_EXCLUSIONS,
)
from src.tennis_scene.analytics.statistics_outcome_gt import GT_POLICY_REASONS
from src.utils.paths import PROJECT_ROOT

WEB = PROJECT_ROOT / "src/tennis_web"
ANALYTICS = PROJECT_ROOT / "src/tennis_scene/analytics"
COPY = WEB / "frontend/src/lib/contract/statistics-ja.json"
JAPANESE = re.compile(r"[ぁ-んァ-ン一-龯]")
CODE = re.compile(r"[a-z][a-z0-9_]*")
REASON_ARGUMENTS = {
    "_unknown": 1,
    "_excluded": 1,
    "_geometry_unresolved": 1,
    "ContactZoneEvidence": 1,
    "Fact": 1,
    "Moment": 2,
    "_missing": 0,
}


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
            _is_reason_field(node.name)
            or node.name in {"_missing_bin", "_point_contact_coverage"}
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


def _produced_reason_codes() -> set[str]:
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
            )
        ),
        WEB / "backend/snapshots.py",
    ]
    trees = [ast.parse(path.read_text(encoding="utf-8")) for path in paths]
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
    reasons = json.loads(COPY.read_text(encoding="utf-8"))["reasons"]
    assert _produced_reason_codes() - reasons.keys() == set()
    assert all(JAPANESE.search(label) for label in reasons.values())
