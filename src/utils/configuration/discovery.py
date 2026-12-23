"""Source-only discovery of executable configuration boundaries."""

from __future__ import annotations

import ast
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from src.utils.configuration.inventory import EXTERNAL_RUNTIME_MODULES, BoundaryKind
from src.utils.configuration.sources import SourceModule, iter_source_modules

__all__ = [
    "DiscoveredRuntimeBoundary",
    "RuntimeBoundaryCollector",
    "discover_runtime_boundaries",
]


@dataclass(frozen=True, slots=True, order=True)
class DiscoveredRuntimeBoundary:
    """Source-only discovery result for one actual invocation boundary."""

    module: str
    callable_name: str
    kind: BoundaryKind
    executable_module: bool
    validator_key: str | None
    validator_callable: str | None
    subprocess_invokers: tuple[str, ...] = ()
    routes: tuple[tuple[str, str, str], ...] = ()
    delegated_boundaries: tuple[tuple[str, str, str, str], ...] = ()


CLI_DISPATCH = "src.utils.configuration.cli.dispatch_cli"

_Function = ast.FunctionDef | ast.AsyncFunctionDef
_CliRoutes = tuple[tuple[str, str, str], ...]


@dataclass(frozen=True, slots=True)
class _ModuleFacts:
    """What one module contributes to discovery, extracted from its tree.

    ``boundaries`` still lack their callers and, for Hydra, the validator that
    another module may register. ``fallback_main`` marks a plain ``main`` whose
    kind depends on whether another module starts it as a subprocess.
    """

    executable: bool
    registrations: Mapping[str, str]
    subprocess_targets: tuple[str, ...]
    boundaries: tuple[DiscoveredRuntimeBoundary, ...]
    fallback_main: bool
    cli_routes: Mapping[str, _CliRoutes]


def _cli_routes(tree: ast.Module, function: ast.AST) -> tuple[tuple[str, str, str], ...] | None:
    """Only literal, nonempty route maps are auditable; never execute imports."""
    imports = {
        alias.asname or alias.name: f"{statement.module}.{alias.name}"
        for statement in tree.body if isinstance(statement, ast.ImportFrom)
        for alias in statement.names
    }
    dispatchers = {name for name, target in imports.items() if target == CLI_DISPATCH}
    if not dispatchers:
        return None
    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id in dispatchers]
    if not calls:
        return None
    if len(calls) != 1 or len(calls[0].args) < 2:
        return ()
    selector, mapping = calls[0].args[:2]
    if not isinstance(selector, ast.Constant) or not isinstance(selector.value, str) or not selector.value:
        return ()
    if not isinstance(mapping, ast.Dict) or not mapping.keys:
        return ()
    routes: list[tuple[str, str, str]] = []
    for key, value in zip(mapping.keys, mapping.values, strict=True):
        if not isinstance(key, ast.Constant) or not isinstance(value, ast.Constant):
            return ()
        if not isinstance(key.value, str) or not key.value or not isinstance(value.value, str) or not value.value:
            return ()
        routes.append((selector.value, key.value, value.value))
    if len({choice for _, choice, _ in routes}) != len(routes):
        return ()
    return tuple(sorted(routes))


def _bind_cli_routes(facts: Mapping[str, _ModuleFacts], discovered: dict[tuple[str, str], DiscoveredRuntimeBoundary]) -> None:
    routes = {
        (module, function): choices
        for module, module_facts in facts.items()
        for function, choices in module_facts.cli_routes.items()
    }

    def leaves(key: tuple[str, str], seen: frozenset[tuple[str, str]]) -> tuple[tuple[str, str, str, str], ...] | None:
        if key in seen:
            return None
        if key not in routes:
            boundary = discovered.get(key)
            if boundary is None or boundary.validator_key is None or boundary.validator_callable is None:
                return None
            return ((key[0], key[1], boundary.validator_key, boundary.validator_callable),)
        if not routes[key]:
            return None
        result: set[tuple[str, str, str, str]] = set()
        for _, _, target in routes[key]:
            module = target if target in facts else f"{target}.__init__"
            child = leaves((module, "main"), seen | {key})
            if child is None:
                return None
            result.update(child)
        return tuple(sorted(result))

    for key, choices in routes.items():
        terminal = leaves(key, frozenset())
        previous = discovered.get(key)
        if previous is None:
            previous = DiscoveredRuntimeBoundary(key[0], key[1], BoundaryKind.CALLABLE,
                facts[key[0]].executable, None, None)
        discovered[key] = replace(previous, kind=BoundaryKind.CALLABLE, routes=choices,
            validator_key=f"{key[0]}.{key[1]}.routes" if terminal else None,
            validator_callable=CLI_DISPATCH if terminal else None,
            delegated_boundaries=terminal or ())


def ast_call_name(node: ast.Call) -> str:
    """Return the terminal source name of an AST call target."""
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _module_string_constants(tree: ast.Module) -> dict[str, str]:
    constants: dict[str, str] = {}
    for statement in tree.body:
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            continue
        value = statement.value
        if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
            continue
        targets = (
            statement.targets
            if isinstance(statement, ast.Assign)
            else (statement.target,)
        )
        for target in targets:
            if isinstance(target, ast.Name):
                constants[target.id] = value.value
    return constants


def _resolved_string(node: ast.AST, constants: Mapping[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    return None


def _contains_named_call(node: ast.AST, name: str) -> bool:
    return any(
        isinstance(child, ast.Call) and ast_call_name(child) == name
        for child in ast.walk(node)
    )


def _has_executable_edge(tree: ast.Module) -> bool:
    for statement in tree.body:
        if (
            isinstance(statement, ast.If)
            and "__main__" in ast.unparse(statement.test)
            and any(isinstance(child, ast.Call) for child in ast.walk(statement))
        ):
            return True
        if (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and ast_call_name(statement.value) in {"main", "_main"}
        ):
            return True
        if isinstance(statement, ast.Raise) and _contains_named_call(statement, "main"):
            return True
    return False


def _hydra_boundary_key(
    call: ast.Call,
    constants: Mapping[str, str],
) -> str | None:
    for keyword in call.keywords:
        if keyword.arg == "validation_boundary":
            return _resolved_string(keyword.value, constants)
    return None


def _hydra_call(node: ast.AST) -> ast.Call | None:
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and ast_call_name(child) == "hydra_main":
            return child
    return None


def _validator_callable_symbol(
    module: str,
    node: ast.AST,
    line: int,
    imports: Mapping[str, str],
) -> str:
    if isinstance(node, ast.Name):
        return imports.get(node.id, f"{module}.{node.id}")
    if isinstance(node, ast.Lambda):
        return f"{module}.<lambda>@{line}"
    return f"{module}.{ast.unparse(node)}"


def _validator_registrations(
    module: str,
    tree: ast.Module,
    constants: Mapping[str, str],
) -> dict[str, str]:
    """Bind the validators registered by a module that calls the registry."""
    registrations: dict[str, str] = {}
    imports = {
        alias.asname or alias.name: f"{statement.module}.{alias.name}"
        for statement in tree.body
        if isinstance(statement, ast.ImportFrom) and statement.module is not None
        for alias in statement.names
    }
    string_sets: dict[str, tuple[str, ...]] = {}
    for statement in tree.body:
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            continue
        value = statement.value
        target_nodes = (
            statement.targets
            if isinstance(statement, ast.Assign)
            else (statement.target,)
        )
        values: tuple[str, ...] = ()
        if isinstance(value, ast.Dict):
            values = tuple(
                key.value
                for key in value.keys
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            )
        elif isinstance(value, (ast.Tuple, ast.List, ast.Set)):
            values = tuple(
                item.value
                for item in value.elts
                if isinstance(item, ast.Constant) and isinstance(item.value, str)
            )
        for target in target_nodes:
            if isinstance(target, ast.Name) and values:
                string_sets[target.id] = values

    for node in ast.walk(tree):
        if (
            not isinstance(node, ast.Call)
            or ast_call_name(node) != "register_boundary_validator"
        ):
            continue
        if len(node.args) != 2:
            continue
        key = _resolved_string(node.args[0], constants)
        if key is not None:
            registrations[key] = _validator_callable_symbol(
                module, node.args[1], node.lineno, imports
            )

    for node in ast.walk(tree):
        if not isinstance(node, ast.For) or not isinstance(node.target, ast.Name):
            continue
        if not isinstance(node.iter, ast.Name):
            continue
        for call in (
            child
            for statement in node.body
            for child in ast.walk(statement)
            if isinstance(child, ast.Call)
            and ast_call_name(child) == "register_boundary_validator"
            and len(child.args) == 2
            and isinstance(child.args[0], ast.Name)
            and child.args[0].id == node.target.id
        ):
            for key in string_sets.get(node.iter.id, ()):
                validator_expression = call.args[1]
                if (
                    isinstance(validator_expression, ast.Call)
                    and len(validator_expression.args) == 1
                    and isinstance(validator_expression.args[0], ast.Name)
                    and validator_expression.args[0].id == node.target.id
                ):
                    rendered = f"{ast.unparse(validator_expression.func)}({key!r})"
                else:
                    rendered = ast.unparse(validator_expression)
                registrations[key] = f"{module}.{rendered}"
    return registrations


def _non_hydra_validator_declarations(
    module: str,
    tree: ast.Module,
    calls: Collection[ast.Call],
) -> dict[str, str]:
    declarations: dict[str, str] = {}
    for statement in tree.body:
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            continue
        value = statement.value
        if (
            not isinstance(value, ast.Call)
            or ast_call_name(value) != "NonHydraPathBoundary"
        ):
            continue
        name_node: ast.AST | None = value.args[0] if value.args else None
        if name_node is None:
            name_node = next(
                (keyword.value for keyword in value.keywords if keyword.arg == "name"),
                None,
            )
        if name_node is None:
            continue
        boundary_name = _resolved_string(name_node, {})
        if boundary_name is None:
            continue
        targets = (
            statement.targets
            if isinstance(statement, ast.Assign)
            else (statement.target,)
        )
        for target in targets:
            if isinstance(target, ast.Name):
                declarations[target.id] = boundary_name
    invoked = {
        child.func.value.id
        for child in calls
        if isinstance(child.func, ast.Attribute)
        and child.func.attr == "validate"
        and isinstance(child.func.value, ast.Name)
    }
    imported_boundary = next(
        (
            f"{statement.module}.NonHydraPathBoundary.validate"
            for statement in tree.body
            if isinstance(statement, ast.ImportFrom)
            and statement.module is not None
            and any(alias.name == "NonHydraPathBoundary" for alias in statement.names)
        ),
        None,
    )
    validator_callable = imported_boundary or f"{module}.NonHydraPathBoundary.validate"
    if validator_callable == "src.utils.configuration.NonHydraPathBoundary.validate":
        validator_callable = (
            "src.utils.configuration.paths.NonHydraPathBoundary.validate"
        )
    return {
        name: validator_callable
        for variable, name in declarations.items()
        if variable in invoked
    }


def _subprocess_module_targets(
    sequences: Collection[ast.List | ast.Tuple],
) -> tuple[str, ...]:
    targets: set[str] = set()
    for node in sequences:
        for index, item in enumerate(node.elts[:-1]):
            next_item = node.elts[index + 1]
            if (
                isinstance(item, ast.Constant)
                and item.value == "-m"
                and isinstance(next_item, ast.Constant)
                and isinstance(next_item.value, str)
            ):
                targets.add(next_item.value)
    return tuple(sorted(targets))


def _validates_paths(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "validate"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "PATH_BOUNDARY"
    )


def _hydra_decorators(function: _Function) -> list[ast.Call]:
    """Return ``hydra_main`` calls decorating the function, then its nested ones."""
    nested = (
        node
        for node in ast.walk(function)
        if node is not function
        and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    return [
        call
        for definition in (function, *nested)
        for decorator in definition.decorator_list
        if (call := _hydra_call(decorator)) is not None
    ]


def _module_facts(source: SourceModule) -> _ModuleFacts:
    """Extract every discovery input of one module from a single walk.

    ``call_names`` rules out the constructs a module cannot contain, so only
    the few modules that use one are searched function by function.
    """
    module, tree = source.name, source.tree
    calls: list[ast.Call] = []
    sequences: list[ast.List | ast.Tuple] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            calls.append(node)
        elif isinstance(node, (ast.List, ast.Tuple)):
            sequences.append(node)
    call_names = {ast_call_name(call) for call in calls}
    constants = _module_string_constants(tree)
    executable = _has_executable_edge(tree)
    non_hydra_validators = _non_hydra_validator_declarations(module, tree, calls)
    functions = {
        function.name: function
        for function in tree.body
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    parser_functions = tuple(
        function
        for function in functions.values()
        if "ArgumentParser" in call_names
        and _contains_named_call(function, "ArgumentParser")
        and f"{module}.{function.name}" != CLI_DISPATCH
    )
    path_validation_functions = (
        tuple(
            function
            for function in functions.values()
            if any(_validates_paths(node) for node in ast.walk(function))
        )
        if any(_validates_paths(call) for call in calls)
        else ()
    )
    boundaries: dict[str, DiscoveredRuntimeBoundary] = {}

    def discover(
        callable_name: str,
        kind: BoundaryKind,
        validator_key: str | None = None,
        validator_callable: str | None = None,
    ) -> None:
        boundaries[callable_name] = DiscoveredRuntimeBoundary(
            module=module,
            callable_name=callable_name,
            kind=kind,
            executable_module=executable,
            validator_key=validator_key,
            validator_callable=validator_callable,
        )

    for function in (
        path_validation_functions
        if non_hydra_validators and path_validation_functions
        else parser_functions
    ):
        validator_key = (
            next(iter(non_hydra_validators))
            if function in path_validation_functions
            else None
        )
        discover(
            function.name,
            BoundaryKind.ARGPARSE if parser_functions else BoundaryKind.CALLABLE,
            validator_key,
            non_hydra_validators[validator_key] if validator_key is not None else None,
        )
    if "hydra_main" in call_names:
        for function in functions.values():
            for hydra_call in _hydra_decorators(function):
                discover(
                    function.name,
                    BoundaryKind.HYDRA,
                    _hydra_boundary_key(hydra_call, constants),
                )
        for statement in tree.body:
            if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                continue
            targets = (
                statement.targets
                if isinstance(statement, ast.Assign)
                else (statement.target,)
            )
            if statement.value is None or not any(
                isinstance(target, ast.Name) and target.id == "main"
                for target in targets
            ):
                continue
            assigned_call = _hydra_call(statement.value)
            if assigned_call is not None:
                discover(
                    "main",
                    BoundaryKind.HYDRA,
                    _hydra_boundary_key(assigned_call, constants),
                )
    fallback_main = not parser_functions and not boundaries and "main" in functions
    if fallback_main:
        discover("main", BoundaryKind.CALLABLE)
    cli_routes = {
        function.name: routes
        for function in tree.body
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
        and (routes := _cli_routes(tree, function)) is not None
    }
    return _ModuleFacts(
        executable=executable,
        registrations=(
            _validator_registrations(module, tree, constants)
            if "register_boundary_validator" in call_names
            else {}
        ),
        subprocess_targets=_subprocess_module_targets(sequences),
        boundaries=tuple(boundaries.values()),
        fallback_main=fallback_main,
        cli_routes=cli_routes,
    )


class RuntimeBoundaryCollector:
    """Accumulate module facts, then bind the boundaries across modules."""

    def __init__(self) -> None:
        self._facts: dict[str, _ModuleFacts] = {}

    def add(self, source: SourceModule) -> None:
        """Extract the facts of one module without keeping its tree."""
        # Exact registrations describe host runtimes outside the repo's Python CLI.
        # audit.inspect_source still checks these files for prohibited source patterns.
        if source.name not in EXTERNAL_RUNTIME_MODULES:
            self._facts[source.name] = _module_facts(source)

    def boundaries(self) -> tuple[DiscoveredRuntimeBoundary, ...]:
        """Return every runtime callable with its actual validator binding."""
        registrations: dict[str, str] = {}
        subprocess_invokers: dict[str, set[str]] = {}
        for module, facts in self._facts.items():
            for key, callable_symbol in facts.registrations.items():
                if key in registrations and registrations[key] != callable_symbol:
                    registrations[key] = "<multiple-bindings>"
                else:
                    registrations[key] = callable_symbol
            for target in facts.subprocess_targets:
                subprocess_invokers.setdefault(target, set()).add(module)

        discovered: dict[tuple[str, str], DiscoveredRuntimeBoundary] = {}
        for module, facts in self._facts.items():
            invokers = tuple(sorted(subprocess_invokers.get(module, ())))
            for boundary in facts.boundaries:
                kind, validator_callable = boundary.kind, boundary.validator_callable
                if kind is BoundaryKind.HYDRA and boundary.validator_key is not None:
                    validator_callable = registrations.get(boundary.validator_key)
                if facts.fallback_main and (
                    invokers or module.endswith(".geometry_bridge")
                ):
                    kind = BoundaryKind.SUBPROCESS_MODULE
                discovered[module, boundary.callable_name] = replace(
                    boundary,
                    kind=kind,
                    validator_callable=validator_callable,
                    subprocess_invokers=invokers,
                )
        _bind_cli_routes(self._facts, discovered)
        return tuple(sorted(discovered.values()))


def discover_runtime_boundaries(
    source_root: Path,
) -> tuple[DiscoveredRuntimeBoundary, ...]:
    """Discover runtime callables and validator bindings directly from source."""
    collector = RuntimeBoundaryCollector()
    for source in iter_source_modules(source_root):
        collector.add(source)
    return collector.boundaries()
