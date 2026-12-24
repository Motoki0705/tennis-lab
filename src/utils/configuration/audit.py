"""Current-source AST audit for strict configuration and path contracts."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import src.utils.configuration.discovery as configuration_discovery
from src.utils.configuration.catalog import adapter_contracts
from src.utils.configuration.inventory import (
    DEFAULT_AUDIT_INVENTORY,
    AuditInventory,
    AuditRule,
)
from src.utils.configuration.sources import iter_source_modules

__all__ = [
    "AuditFinding",
    "AuditOptions",
    "AuditReport",
    "BoundaryAuditIssue",
    "audit_source",
    "inspect_source",
    "run_configuration_audit",
]


@dataclass(frozen=True, slots=True, order=True)
class AuditFinding:
    """One prohibited construct detected in current source."""

    module: str
    qualified_name: str
    line: int
    column: int
    rule: AuditRule


@dataclass(frozen=True, slots=True)
class AuditOptions:
    """Presentation choices for one read-only audit run."""

    show_contracts: bool = False
    show_discovered_boundaries: bool = False


@dataclass(frozen=True, slots=True)
class AuditReport:
    """Current-source findings and runtime-boundary violations."""

    findings: tuple[AuditFinding, ...]
    boundary_issues: tuple[BoundaryAuditIssue, ...] = field(default_factory=tuple)
    discovered_boundaries: tuple[
        configuration_discovery.DiscoveredRuntimeBoundary, ...
    ] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        """Whether current source satisfies every audit contract."""

        return not self.findings and not self.boundary_issues


@dataclass(frozen=True, slots=True, order=True)
class BoundaryAuditIssue:
    """One omitted, stale, unbound, or silently non-executable boundary."""

    boundary_id: str
    reason: str


_ScopeNode = ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef

# Two thirds of all nodes: no rule looks at them on their own, and nothing a
# rule looks at is below them.
_LEAVES = (
    ast.Name,
    ast.Constant,
    ast.expr_context,
    ast.boolop,
    ast.cmpop,
    ast.operator,
    ast.unaryop,
)


@dataclass(frozen=True, slots=True)
class _Scope:
    """Nodes of one lexical scope, collected in a single walk of the module.

    Name inference reads only ``inferred``: the scope's own body, without
    nested definitions and lambdas. The rules apply to ``checked``, which also
    covers its lambdas, decorators, defaults and base classes.
    """

    node: _ScopeNode
    inferred: tuple[ast.AST, ...]
    checked: tuple[ast.Call | ast.BoolOp | ast.Subscript, ...]
    children: tuple[_Scope, ...]


def _collect_scope(node: _ScopeNode, parents: dict[int, ast.AST]) -> _Scope:
    """Split one definition into scopes and record parents of boolean operators."""
    inferred: list[ast.AST] = []
    checked: list[ast.Call | ast.BoolOp | ast.Subscript] = []
    children: list[_Scope] = []
    body = {id(statement) for statement in node.body}

    def visit(current: ast.AST, infer: bool) -> None:
        if isinstance(current, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            children.append(_collect_scope(current, parents))
            return
        if infer and isinstance(
            current, (ast.Call, ast.Assign, ast.AnnAssign, ast.For, ast.AsyncFor)
        ):
            inferred.append(current)
        if isinstance(current, (ast.Call, ast.BoolOp, ast.Subscript)):
            checked.append(current)
        elif isinstance(current, ast.Lambda):
            infer = False
        for child in ast.iter_child_nodes(current):
            if isinstance(child, _LEAVES):
                continue
            if isinstance(child, (ast.BoolOp, ast.UnaryOp)):
                parents[id(child)] = current
            visit(child, infer)

    for child in ast.iter_child_nodes(node):
        visit(child, id(child) in body)
    return _Scope(node, tuple(inferred), tuple(checked), tuple(children))


class _ModuleAuditor:
    """Check every scope of one module against the names it inherits."""

    def __init__(self, module: str, tree: ast.Module) -> None:
        self.module = module
        self.scope: list[str] = []
        self.mapping_names: list[set[str]] = []
        self.configuration_value_names: list[set[str]] = []
        self.findings: list[AuditFinding] = []
        self._parents: dict[int, ast.AST] = {}
        root = _collect_scope(tree, self._parents)
        self._audit(root, _semantic_mapping_names(root.inferred, (), callable_name=""))

    @property
    def qualified_name(self) -> str:
        return ".".join(self.scope) if self.scope else "<module>"

    def _record(self, node: ast.expr | ast.stmt, rule: AuditRule) -> None:
        self.findings.append(
            AuditFinding(
                module=self.module,
                qualified_name=self.qualified_name,
                line=node.lineno,
                column=node.col_offset,
                rule=rule,
            )
        )

    def _audit(self, scope: _Scope, mappings: set[str]) -> None:
        self.mapping_names.append(mappings)
        self.configuration_value_names.append(
            _semantic_configuration_value_names(
                scope.inferred,
                mappings,
                initial_values=(
                    self.configuration_value_names[-1]
                    if self.configuration_value_names
                    else None
                ),
            )
        )
        for node in scope.checked:
            if isinstance(node, ast.Call):
                self._check_call(node)
            elif isinstance(node, ast.BoolOp):
                self._check_boolean_operator(node)
            else:
                self._check_subscript(node)
        for child in scope.children:
            definition = child.node
            assert not isinstance(definition, ast.Module)
            self.scope.append(definition.name)
            self._audit(
                child,
                mappings | _class_mapping_attributes(child, definition)
                if isinstance(definition, ast.ClassDef)
                else _semantic_mapping_names(
                    child.inferred,
                    _function_arguments(definition),
                    callable_name=definition.name,
                    initial_mappings=mappings,
                ),
            )
            self.scope.pop()
        self.configuration_value_names.pop()
        self.mapping_names.pop()

    def _check_call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Attribute):
            configured_receiver = _is_configuration_route(
                node.func.value,
                self.mapping_names[-1],
            )
            if configured_receiver and node.func.attr == "get" and len(node.args) >= 2:
                self._record(node, AuditRule.GET_WITH_FALLBACK)
            if (
                node.func.attr == "get"
                and isinstance(node.func.value, ast.Call)
                and isinstance(node.func.value.func, ast.Attribute)
                and node.func.value.func.attr == "get"
                and _is_configuration_route(
                    node.func.value.func.value,
                    self.mapping_names[-1],
                )
            ):
                self._record(node, AuditRule.CHAINED_GET)
            if configured_receiver and node.func.attr == "setdefault":
                self._record(node, AuditRule.SETDEFAULT)
            if node.func.attr == "to_absolute_path":
                self._record(node, AuditRule.HYDRA_ABSOLUTE_PATH)
            if node.func.attr in {"cwd", "getcwd"} and (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id in {"Path", "os"}
                or isinstance(node.func.value, ast.Attribute)
                and ast.unparse(node.func.value) == "os.path"
            ):
                self._record(node, AuditRule.PROCESS_CWD)
        if isinstance(node.func, ast.Name) and node.func.id == "to_absolute_path":
            self._record(node, AuditRule.HYDRA_ABSOLUTE_PATH)
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 3
            and _is_configuration_route(node.args[0], self.mapping_names[-1])
        ):
            self._record(node, AuditRule.GETATTR_WITH_FALLBACK)
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "Path"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and _looks_like_runtime_path_literal(node.args[0].value)
        ):
            self._record(node.args[0], AuditRule.RUNTIME_PATH_LITERAL)
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "Path"
            and node.args
            and _contains_configuration_value(
                node.args[0],
                self.mapping_names[-1],
                self.configuration_value_names[-1],
            )
        ):
            self._record(node, AuditRule.RAW_PATH_CONSTRUCTION)

    def _check_boolean_operator(self, node: ast.BoolOp) -> None:
        if (
            isinstance(node.op, ast.Or)
            and not _is_predicate_expression(node, self._parents)
            and not any(_is_explicit_boolean_value(value) for value in node.values)
            and _contains_configuration_value(
                node,
                self.mapping_names[-1],
                self.configuration_value_names[-1],
            )
        ):
            self._record(node, AuditRule.NULL_COALESCING)

    def _check_subscript(self, node: ast.Subscript) -> None:
        if (
            self.module != "src.utils.paths"
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "parents"
            and _contains_dunder_file(node.value.value)
        ):
            self._record(node, AuditRule.FILE_PARENT_INDEX)


def _contains_dunder_file(node: ast.AST) -> bool:
    return any(
        isinstance(child, ast.Name) and child.id == "__file__"
        for child in ast.walk(node)
    )


_RUNTIME_PATH_SEGMENTS = (
    "data/",
    "outputs/",
    "output/",
    "checkpoints/",
    "checkpoint/",
    "ckpt/",
    "cache/",
    ".cache/",
    "third_party/",
    "external/",
    "build/",
)


def _looks_like_runtime_path_literal(value: str) -> bool:
    normalized = value.strip().replace("\\", "/").lower()
    if (
        not normalized
        or "\n" in normalized
        or normalized.startswith(("http://", "https://"))
    ):
        return False
    return any(segment in normalized for segment in _RUNTIME_PATH_SEGMENTS)


_MAPPING_CALL_NAMES = {
    "as_config_mapping",
    "as_mapping",
    "exact_config_mapping",
    "exact_mapping",
    "require_config_mapping",
    "_exact",
    "_mapping",
    "_model_mapping",
    "_plain",
}


def _function_arguments(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[ast.arg, ...]:
    return (
        *node.args.posonlyargs,
        *node.args.args,
        *node.args.kwonlyargs,
    )


def _annotation_name(annotation: ast.expr | None) -> str:
    return "" if annotation is None else ast.unparse(annotation).lower()


def _mapping_annotation(annotation: ast.expr | None) -> bool:
    rendered = _annotation_name(annotation)
    return "dictconfig" in rendered or bool(
        re.search(r"(^|[^a-z])(dict|mapping)([^a-z]|$)", rendered)
    )


def _assigned_names(statement: ast.Assign | ast.AnnAssign) -> tuple[str, ...]:
    targets = statement.targets if isinstance(statement, ast.Assign) else (statement.target,)
    return tuple(
        ast.unparse(target)
        for target in targets
        if isinstance(target, (ast.Name, ast.Attribute))
    )


def _is_named(node: ast.AST, names: set[str]) -> bool:
    """Return whether ``node`` is written exactly as one of the inferred names.

    Every inferred name comes from an argument or a ``Name``/``Attribute``
    target, so the source text of any other expression can never match.
    """
    if not names:
        return False
    if isinstance(node, ast.Name):
        return node.id in names
    if not isinstance(node, ast.Attribute):
        return False
    attributes: list[str] = []
    root: ast.expr = node
    while isinstance(root, ast.Attribute):
        attributes.append(root.attr)
        root = root.value
    if not isinstance(root, ast.Name):
        return ast.unparse(node) in names
    return ".".join((root.id, *reversed(attributes))) in names


def _bound_names(target: ast.expr) -> tuple[str, ...]:
    if isinstance(target, (ast.Name, ast.Attribute)):
        return (ast.unparse(target),)
    if isinstance(target, (ast.Tuple, ast.List)):
        return tuple(name for child in target.elts for name in _bound_names(child))
    return ()


def _call_returns_mapping(node: ast.AST, mapping_names: set[str]) -> bool:
    if not isinstance(node, ast.Call):
        return False
    name = configuration_discovery.ast_call_name(node).lower()
    if name in _MAPPING_CALL_NAMES:
        return True
    configuration_arguments = (*node.args, *(item.value for item in node.keywords))
    if name.startswith("validate_"):
        return any(
            _contains_configuration_route(argument, mapping_names)
            for argument in configuration_arguments
        )
    if name == "validate" and isinstance(node.func, ast.Attribute):
        receiver = ast.unparse(node.func.value).lower()
        return "schema" in receiver or any(
            _contains_configuration_route(argument, mapping_names)
            for argument in configuration_arguments
        )
    if name == "cast" and len(node.args) >= 2:
        return _mapping_annotation(node.args[0])
    return False


def _semantic_mapping_names(
    scoped_nodes: Sequence[ast.AST],
    arguments: Sequence[ast.arg],
    *,
    callable_name: str,
    initial_mappings: set[str] | None = None,
) -> set[str]:
    """Infer raw configuration mappings without tainting derived scalar values."""

    mapping_names = set() if initial_mappings is None else set(initial_mappings)
    accepts_mappings = any(token in callable_name for token in ("config", "boundary"))
    mapping_names.update({
        argument.arg
        for argument in arguments
        if _mapping_annotation(argument.annotation)
        and (accepts_mappings or "dictconfig" in _annotation_name(argument.annotation))
    })
    for call in (
        child
        for child in scoped_nodes
        if isinstance(child, ast.Call)
        and isinstance(child.func, ast.Attribute)
        and child.func.attr == "__init__"
    ):
        if any(_is_configuration_route(argument, mapping_names) for argument in call.args):
            mapping_names.add("self.config")
    for statement in scoped_nodes:
        if (
            accepts_mappings
            and isinstance(statement, ast.AnnAssign)
            and _mapping_annotation(statement.annotation)
        ):
            mapping_names.update(_assigned_names(statement))
        if (
            isinstance(statement, (ast.For, ast.AsyncFor))
            and _contains_configuration_route(statement.iter, mapping_names)
        ):
            mapping_names.update(_bound_names(statement.target))
    changed = True
    while changed:
        changed = False
        for statement in scoped_nodes:
            if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                continue
            value = statement.value
            if value is None:
                continue
            if not _is_named(value, mapping_names) and not _call_returns_mapping(
                value, mapping_names
            ):
                continue
            before = len(mapping_names)
            mapping_names.update(_assigned_names(statement))
            changed |= len(mapping_names) != before
    return mapping_names


def _semantic_configuration_value_names(
    scoped_nodes: Sequence[ast.AST],
    mapping_names: set[str],
    *,
    initial_values: set[str] | None = None,
) -> set[str]:
    """Infer direct scalar aliases sourced from raw configuration mappings."""

    value_names = set() if initial_values is None else set(initial_values)
    assignments = tuple(
        statement
        for statement in scoped_nodes
        if isinstance(statement, (ast.Assign, ast.AnnAssign))
        and statement.value is not None
    )
    changed = True
    while changed:
        changed = False
        for statement in assignments:
            value = statement.value
            if value is None:
                continue
            if not _is_raw_configuration_value(
                value,
                mapping_names,
                value_names,
            ):
                continue
            before = len(value_names)
            value_names.update(_assigned_names(statement))
            changed |= len(value_names) != before
    return value_names


def _is_raw_configuration_value(
    node: ast.AST,
    mapping_names: set[str],
    value_names: set[str],
) -> bool:
    if _is_named(node, value_names):
        return True
    if isinstance(node, (ast.Attribute, ast.Subscript)):
        return _is_configuration_route(node, mapping_names)
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"get", "__getitem__"}
        and _is_configuration_route(node.func.value, mapping_names)
    )


def _class_mapping_attributes(scope: _Scope, node: ast.ClassDef) -> set[str]:
    """Infer raw configuration mappings retained on an instance."""

    declared_mappings = {
        f"self.{statement.target.id}"
        for statement in node.body
        if isinstance(statement, ast.AnnAssign)
        and isinstance(statement.target, ast.Name)
        and _mapping_annotation(statement.annotation)
        and (
            statement.target.id.lower() in {"cfg", "config"}
            or statement.target.id.lower().endswith(("_cfg", "_config"))
        )
    }
    constructor = next(
        (
            child
            for child in scope.children
            if isinstance(child.node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and child.node.name == "__init__"
            and any(child.node is statement for statement in node.body)
        ),
        None,
    )
    if constructor is None:
        return declared_mappings
    assert isinstance(constructor.node, (ast.FunctionDef, ast.AsyncFunctionDef))
    mappings = _semantic_mapping_names(
        constructor.inferred,
        _function_arguments(constructor.node),
        callable_name=constructor.node.name,
    )
    return declared_mappings | {
        name for name in mappings if name.startswith("self.")
    }


def _is_configuration_route(node: ast.AST, mapping_names: set[str]) -> bool:
    current = node
    while isinstance(current, (ast.Attribute, ast.Subscript, ast.Call)):
        if _is_named(current, mapping_names):
            return True
        if isinstance(current, ast.Call):
            return _call_returns_mapping(current, mapping_names)
        current = current.value
    return _is_named(current, mapping_names)


def _contains_configuration_route(node: ast.AST, mapping_names: set[str]) -> bool:
    return any(
        (
            isinstance(child, (ast.Attribute, ast.Subscript))
            and _is_configuration_route(child, mapping_names)
        )
        or (isinstance(child, ast.Name) and child.id in mapping_names)
        for child in ast.walk(node)
    )


def _contains_configuration_value(
    node: ast.AST,
    mapping_names: set[str],
    value_names: set[str],
) -> bool:
    return _contains_configuration_route(node, mapping_names) or any(
        _is_named(child, value_names) for child in ast.walk(node)
    )


def _is_explicit_boolean_value(node: ast.AST) -> bool:
    """Return whether one ``or`` operand is intrinsically a truth predicate."""
    return (
        isinstance(node, (ast.Compare, ast.BoolOp))
        or isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.Not)
        or isinstance(node, ast.Constant)
        and type(node.value) is bool
        or isinstance(node, ast.Call)
        and configuration_discovery.ast_call_name(node)
        in {"all", "any", "bool", "isinstance", "issubclass"}
    )


def _is_predicate_expression(
    node: ast.AST,
    parents: Mapping[int, ast.AST],
) -> bool:
    """Return whether an expression contributes to control-flow truth testing."""
    current = node
    parent = parents.get(id(current))
    while isinstance(parent, (ast.BoolOp, ast.UnaryOp)):
        current = parent
        parent = parents.get(id(current))
    return (
        isinstance(parent, (ast.If, ast.IfExp, ast.While, ast.Assert))
        and parent.test is current
        or isinstance(parent, ast.comprehension)
        and current in parent.ifs
    )


def audit_source(
    source_root: Path,
    *,
    inventory: AuditInventory = DEFAULT_AUDIT_INVENTORY,
) -> tuple[AuditFinding, ...]:
    """Return prohibited findings under source_root in stable order."""

    return inspect_source(source_root, inventory=inventory).findings


def inspect_source(
    source_root: Path,
    *,
    inventory: AuditInventory = DEFAULT_AUDIT_INVENTORY,
) -> AuditReport:
    """Inspect current source without a checked-in source snapshot."""

    findings: list[AuditFinding] = []
    boundaries = configuration_discovery.RuntimeBoundaryCollector()
    for module in iter_source_modules(source_root):
        findings.extend(_ModuleAuditor(module.name, module.tree).findings)
        boundaries.add(module)
    discovered_boundaries = boundaries.boundaries()
    return AuditReport(
        findings=tuple(sorted(set(findings))),
        boundary_issues=_inspect_boundaries(
            inventory,
            discovered=discovered_boundaries,
        ),
        discovered_boundaries=discovered_boundaries,
    )


def _inspect_boundaries(
    inventory: AuditInventory,
    *,
    discovered: Sequence[configuration_discovery.DiscoveredRuntimeBoundary],
) -> tuple[BoundaryAuditIssue, ...]:
    issues: list[BoundaryAuditIssue] = []
    expected = {
        (boundary.module, boundary.callable_name): boundary
        for boundary in inventory.boundaries
    }
    actual = {
        (boundary.module, boundary.callable_name): boundary for boundary in discovered
    }
    for key in sorted(set(actual) - set(expected)):
        actual_candidate = actual[key]
        issues.append(
            BoundaryAuditIssue(
                boundary_id=f"{actual_candidate.module}:{actual_candidate.callable_name}",
                reason=f"discoverable {actual_candidate.kind.value} boundary is omitted from the explicit inventory",
            )
        )
    for key in sorted(set(expected) - set(actual)):
        expected_candidate = expected[key]
        issues.append(
            BoundaryAuditIssue(
                boundary_id=f"{expected_candidate.module}:{expected_candidate.callable_name}",
                reason="runtime boundary inventory entry is stale or its actual callable is not discoverable",
            )
        )
    for key in sorted(set(expected) & set(actual)):
        expected_boundary = expected[key]
        actual_boundary = actual[key]
        boundary_id = f"{expected_boundary.module}:{expected_boundary.callable_name}"
        if expected_boundary.routes != actual_boundary.routes:
            issues.append(BoundaryAuditIssue(boundary_id, "CLI selector routes differ from the declared entry points"))
        if expected_boundary.kind is not actual_boundary.kind:
            issues.append(
                BoundaryAuditIssue(
                    boundary_id,
                    "boundary kind mismatch: "
                    f"inventory={expected_boundary.kind.value}, source={actual_boundary.kind.value}",
                )
            )
        if expected_boundary.executable_module != actual_boundary.executable_module:
            issues.append(
                BoundaryAuditIssue(
                    boundary_id,
                    "executable-module declaration mismatch: "
                    f"inventory={expected_boundary.executable_module}, "
                    f"source={actual_boundary.executable_module}",
                )
            )
        if expected_boundary.validator_key != actual_boundary.validator_key:
            issues.append(
                BoundaryAuditIssue(
                    boundary_id,
                    "validator key mismatch: "
                    f"inventory={expected_boundary.validator_key!r}, "
                    f"source={actual_boundary.validator_key!r}",
                )
            )
        if expected_boundary.validator_callable != actual_boundary.validator_callable:
            issues.append(
                BoundaryAuditIssue(
                    boundary_id,
                    "actual validator callable mismatch: "
                    f"inventory={expected_boundary.validator_callable!r}, "
                    f"source={actual_boundary.validator_callable!r}",
                )
            )
        if (
            actual_boundary.validator_key is None
            or actual_boundary.validator_callable is None
        ):
            issues.append(
                BoundaryAuditIssue(
                    boundary_id,
                    "runtime boundary has no actual pre-side-effect validator binding",
                )
            )
        if (
            actual_boundary.subprocess_invokers
            and not actual_boundary.executable_module
        ):
            issues.append(
                BoundaryAuditIssue(
                    boundary_id,
                    "python -m subprocess target has no executable module edge; "
                    "invoked by " + ", ".join(actual_boundary.subprocess_invokers),
                )
            )
    return tuple(sorted(issues))


def _render(findings: Iterable[AuditFinding]) -> str:
    return "\n".join(
        f"{finding.module}:{finding.line}:{finding.column}: "
        f"{finding.rule.value} ({finding.qualified_name})"
        for finding in findings
    )


def _render_boundary(inventory: AuditInventory) -> str:
    return "\n".join(
        "\t".join(
            (
                boundary.domain,
                boundary.module,
                boundary.callable_name,
                boundary.kind.value,
                str(boundary.executable_module),
                boundary.validator_key or "<unbound>",
                boundary.validator_callable or "<unbound>",
                boundary.configuration_authority or "<unbound>",
                boundary.path_authority,
                boundary.validation_target,
                boundary.required_policy,
                boundary.optional_policy,
                boundary.default_authority,
                boundary.precedence_authority,
            )
        )
        for boundary in inventory.boundaries
    )


def _render_adapter_contracts() -> str:
    """Render every typed adapter field from the single source catalog."""

    return "\n".join(
        "\t".join(
            (
                contract.adapter_symbol,
                field.path,
                "|".join(field.expected_types),
                "required" if field.required else "optional",
                field.default_policy.value,
                field.precedence_authority.value,
            )
        )
        for contract in adapter_contracts()
        for field in contract.inspect()
    )


def run_configuration_audit(source_root: Path, options: AuditOptions) -> int:
    """Run the read-only audit and return nonzero for any violation."""

    report = inspect_source(source_root.resolve())
    if options.show_contracts:
        print(_render_boundary(DEFAULT_AUDIT_INVENTORY))
        print(_render_adapter_contracts())
    if options.show_discovered_boundaries:
        for boundary in report.discovered_boundaries:
            print(
                "\t".join(
                    (
                        boundary.module,
                        boundary.callable_name,
                        boundary.kind.value,
                        str(boundary.executable_module),
                        boundary.validator_key or "<unbound>",
                        boundary.validator_callable or "<unbound>",
                        ",".join(boundary.subprocess_invokers),
                    )
                )
            )
    if report.findings:
        print(_render(report.findings))
        print(f"Prohibited findings: {len(report.findings)}")
    if report.boundary_issues:
        for issue in report.boundary_issues:
            print(f"runtime boundary: {issue.boundary_id}: {issue.reason}")
    if not report.passed:
        return 1
    print(
        "Strict configuration/path audit passed against current source; "
        f"{len(report.discovered_boundaries)} runtime boundaries verified."
    )
    return 0
