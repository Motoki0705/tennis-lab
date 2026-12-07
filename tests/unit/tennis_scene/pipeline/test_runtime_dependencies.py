"""Import boundaries for execution and its scene exporter."""

import ast
from importlib.util import resolve_name

from src.utils.paths import PROJECT_ROOT


def test_runtime_and_scene_export_do_not_import_components_or_apps() -> None:
    pipeline = PROJECT_ROOT / "src/tennis_scene/pipeline"
    forbidden = (
        "src.tennis_scene.pipeline.components",
        "src.tennis_scene.pipeline.orchestration",
        "src.tennis_scene.pipeline.recipes",
        "src.tennis_scene.human_annotation",
        "src.tennis_scene.scripts",
        "src.tennis_scene.visualization",
    )
    violations = []
    for path in [*(pipeline / "runtime").rglob("*.py"), pipeline / "storage/scene_export.py"]:
        relative = path.relative_to(PROJECT_ROOT)
        package = ".".join(relative.parent.parts)
        for statement in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(statement, ast.ImportFrom):
                module = resolve_name("." * statement.level + (statement.module or ""), package)
                names = [f"{module}.{alias.name}" for alias in statement.names]
            elif isinstance(statement, ast.Import):
                names = [alias.name for alias in statement.names]
            else:
                continue
            for name in names:
                if any(name == prefix or name.startswith(f"{prefix}.") for prefix in forbidden):
                    violations.append(f"{relative}:{statement.lineno} imports {name}")
    assert not violations, "\n".join(violations)
