"""Project-specific developer commands exposed through :mod:`spin`."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import click

REPO_ROOT = Path(__file__).resolve().parent.parent
NHT_ROOT_RELATIVE = Path("third_party/nht")
NHT_TRAINER_VENV_RELATIVE = NHT_ROOT_RELATIVE / ".trainer-venv"
NHT_TRAINER_PYTHON_RELATIVE = NHT_TRAINER_VENV_RELATIVE / "bin/python"
NHT_TRAINER_REQUIREMENTS_RELATIVE = NHT_ROOT_RELATIVE / "gsplat/examples/requirements.txt"
NHT_TRAINER_RELATIVE = NHT_ROOT_RELATIVE / "gsplat/examples/simple_trainer_nht.py"
NHT_ADAPTER_RELATIVE = NHT_ROOT_RELATIVE / "nht_pipeline/nht_adapter.py"
NHT_PUBLIC_COMMANDS = ("nht-reconstruct", "nht-render")
NHT_TOOL_ENVIRONMENT = "nht"
NHT_PYTHON_VERSION = "3.11"
NHT_TORCH_VERSION = "2.9.1"
NHT_TORCHVISION_VERSION = "0.24.1"
NHT_TORCH_BACKEND = "cu130"
NHT_TINYCUDANN_REQUIREMENT = (
    "tinycudann @ git+https://github.com/NVlabs/tiny-cuda-nn/"
    "@749dd70c5afc5a9dadb85e5652ed65d55e0ba187#subdirectory=bindings/torch"
)
DEFAULT_BASE = "origin/main"
DEFAULT_LINT_PATHS = ("src", "tests", "scripts", ".agents", ".spin")
DEFAULT_TYPECHECK_PATHS = ("src", "tests", ".spin/cmds.py")
CROSS_MODULE_PATHS = ("src", "tests")
# Names, attributes and arguments that do not exist fail whenever the line runs. Value
# types (arg-type, assignment, index, union-attr, ...) are left out: most reports there
# are local variables reused for another type, not mistakes.
CROSS_MODULE_ERROR_CODES = frozenset(
    {
        "abstract",
        "attr-defined",
        "call-arg",
        "call-overload",
        "name-defined",
        "override",
        "typeddict-item",
        "typeddict-unknown-key",
        "used-before-def",
    }
)
CI_MARKER_EXPRESSION = "not local_data and not cuda and not postgres"
UNIT_MARKER_EXPRESSION = (
    f"{CI_MARKER_EXPRESSION} and not system_deps and not integration and not e2e"
)
PYTHON_SUFFIXES = frozenset({".py", ".pyi"})


def _run(
    command: Sequence[str],
    *,
    environment: Mapping[str, str] | None = None,
) -> None:
    click.secho(f"$ {shlex.join(command)}", dim=True)
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        check=False,
        env=dict(environment) if environment is not None else None,
    )
    if result.returncode != 0:
        raise click.exceptions.Exit(result.returncode)


def _git_output(args: Sequence[str]) -> bytes:
    result = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        raise click.ClickException(detail or f"git {' '.join(args)} failed")
    return result.stdout


def _changed_python_files(base: str) -> tuple[str, ...]:
    base_check = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}"],
        cwd=REPO_ROOT,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if base_check.returncode != 0:
        raise click.ClickException(
            f"Git base {base!r} was not found. Fetch it or pass --base <ref>."
        )

    scope = list(DEFAULT_LINT_PATHS)
    changed = _git_output(
        ["diff", "--name-only", "--diff-filter=ACMR", "-z", base, "--", *scope]
    )
    untracked = _git_output(
        ["ls-files", "--others", "--exclude-standard", "-z", "--", *scope]
    )
    names = {
        name
        for name in (changed + untracked).decode(errors="surrogateescape").split("\0")
        if name
    }
    return tuple(
        sorted(
            name
            for name in names
            if Path(name).suffix in PYTHON_SUFFIXES and (REPO_ROOT / name).is_file()
        )
    )


def _run_lint(paths: Sequence[str], *, fix: bool = False) -> None:
    command = [sys.executable, "-m", "ruff", "check"]
    if fix:
        command.append("--fix")
    command.extend(paths)
    _run(command)


def _run_import_check() -> None:
    _run([sys.executable, "-m", "scripts.check_imports"])


def _run_typecheck(paths: Sequence[str]) -> None:
    _run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--follow-imports=skip",
            *paths,
        ]
    )


def _run_cross_module_typecheck() -> None:
    # Imported here because the other commands also run without mypy installed.
    from mypy.errorcodes import error_codes

    unknown = CROSS_MODULE_ERROR_CODES - error_codes.keys()
    if unknown:
        raise click.ClickException(f"mypy has no error code {', '.join(sorted(unknown))}")
    _run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--num-workers=4",
            # The commit hook uses other options, which would invalidate a shared cache.
            "--cache-dir=.mypy_cache/cross-module",
            *(
                f"--disable-error-code={code}"
                for code in sorted(error_codes.keys() - CROSS_MODULE_ERROR_CODES)
            ),
            *CROSS_MODULE_PATHS,
        ]
    )


def _pytest_command(
    *,
    include_environmental: bool,
    unit_ci: bool,
    coverage: bool,
    serial: bool,
    extra_args: Sequence[str],
) -> list[str]:
    command = [sys.executable, "-m", "pytest"]
    if unit_ci:
        command.extend(
            [
                "tests/unit",
                "src/tennis_web/tests",
                "-m",
                UNIT_MARKER_EXPRESSION,
                "-p",
                "scripts.ci_metrics.unit_plugin",
                "-p",
                "scripts.ci_metrics.require_execution",
            ]
        )
    elif not include_environmental:
        command.extend(["-m", CI_MARKER_EXPRESSION])
    if coverage:
        command.extend(["--cov=src", "--cov-report=term-missing"])
    if serial:
        command.extend(["-n", "0"])
    command.extend(extra_args)
    return command


@click.command(context_settings={"ignore_unknown_options": True, "help_option_names": []})
@click.argument("arguments", nargs=-1, type=click.UNPROCESSED)
def setup(arguments: tuple[str, ...]) -> None:
    """Prepare a locked development or scene environment."""
    _run(["bash", ".spin/bootstrap.sh", *arguments])


def _launch(entry: str, arguments: Sequence[str]) -> None:
    """Run an ops entry from the active runtime generation through ``tl``."""
    launcher = shutil.which("tl")
    if launcher is None:
        raise click.ClickException(
            "tl is not installed; see .agents/ops/native/README.md#初回移行"
        )
    result = subprocess.run([launcher, entry, *arguments], cwd=REPO_ROOT, check=False)
    raise click.exceptions.Exit(result.returncode)


@click.command(
    context_settings={"ignore_unknown_options": True, "help_option_names": []}
)
@click.argument("arguments", nargs=-1, type=click.UNPROCESSED)
def ops(arguments: tuple[str, ...]) -> None:
    """Control operational jobs: status/install/on/off/run/logs [target]."""
    _launch("ops", arguments)


@click.command(
    context_settings={"ignore_unknown_options": True, "help_option_names": []}
)
@click.argument("arguments", nargs=-1, type=click.UNPROCESSED)
def worktrees(arguments: tuple[str, ...]) -> None:
    """Scan or forcibly expire worktrees: scan/cleanup [--dry-run]."""
    _launch("worktree-cleanup", arguments)


def _uv_tool_bin_directory() -> Path | None:
    result = subprocess.run(
        ["uv", "tool", "dir", "--bin"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    rendered = result.stdout.strip()
    return Path(rendered) if rendered else None


def _uv_tool_directory() -> Path | None:
    result = subprocess.run(
        ["uv", "tool", "dir"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    rendered = result.stdout.strip()
    return Path(rendered) if rendered else None


def _nht_cuda_build_environment() -> Mapping[str, str]:
    """Expose WSL's CUDA driver import library only while extensions build."""
    environment = dict(os.environ)
    wsl_driver_directory = Path("/usr/lib/wsl/lib")
    if (wsl_driver_directory / "libcuda.so").is_file():
        current = environment.get("LIBRARY_PATH")
        entries = [str(wsl_driver_directory)]
        if current:
            entries.append(current)
        environment["LIBRARY_PATH"] = os.pathsep.join(entries)
    return environment


@click.command("setup-nht")
@click.option(
    "--with-sfm-learned",
    is_flag=True,
    help="Install the optional HLOC/ALIKED/LightGlue retry backend.",
)
@click.option(
    "--render-only",
    is_flag=True,
    help="Install the public rendering runtime without rebuilding the trainer.",
)
def setup_nht(with_sfm_learned: bool, render_only: bool) -> None:
    """Install isolated NHT public CLIs and its dedicated trainer runtime."""
    if render_only and with_sfm_learned:
        raise click.ClickException("--render-only cannot be combined with --with-sfm-learned.")
    relative_root = NHT_ROOT_RELATIVE.as_posix()
    _run(
        [
            "git",
            "submodule",
            "update",
            "--init",
            "--recursive",
            "--checkout",
            relative_root,
        ]
    )
    extras = ["aov"]
    if with_sfm_learned:
        extras.append("sfm-learned")
    package = f"{relative_root}[{','.join(extras)}]"
    _run(
        [
            "uv",
            "tool",
            "install",
            "--force",
            "--python",
            NHT_PYTHON_VERSION,
            "--editable",
            "--with",
            f"torch=={NHT_TORCH_VERSION}",
            "--with",
            f"torchvision=={NHT_TORCHVISION_VERSION}",
            "--torch-backend",
            NHT_TORCH_BACKEND,
            package,
        ]
    )
    tool_directory = _uv_tool_directory()
    if tool_directory is None:
        raise click.ClickException(
            "NHT was installed, but `uv tool dir` did not return a directory."
        )
    tool_python = tool_directory / NHT_TOOL_ENVIRONMENT / "bin/python"
    cuda_build_environment = {
        **_nht_cuda_build_environment(),
        "PATH": f"{tool_python.parent}{os.pathsep}{os.environ.get('PATH', '')}",
    }
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(tool_python),
            "setuptools<81",
            "wheel",
            "ninja",
            "rich",
        ]
    )
    # Build against the installed pinned Torch, rather than an isolated builder's
    # unconstrained Torch ABI. Import the native module below without JIT fallback.
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(tool_python),
            "--no-build-isolation",
            "--no-cache",
            "--reinstall-package",
            "gsplat",
            "--torch-backend",
            NHT_TORCH_BACKEND,
            f"torch=={NHT_TORCH_VERSION}",
            "--editable",
            f"{relative_root}/gsplat",
        ],
        environment=cuda_build_environment,
    )
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(tool_python),
            "--no-build-isolation",
            "--no-cache",
            NHT_TINYCUDANN_REQUIREMENT,
        ],
        environment=cuda_build_environment,
    )
    _run(
        [
            "uv",
            "run",
            "--python",
            str(tool_python),
            "--no-project",
            "--",
            "python",
            "-c",
            "from gsplat import csrc; "
            "from gsplat.nht.deferred_shader import DeferredShaderModule",
        ]
    )
    if render_only:
        _validate_nht_public_commands()
        click.echo("NHT rendering runtime is ready; trainer setup was not requested.")
        return
    trainer_python = NHT_TRAINER_PYTHON_RELATIVE.as_posix()
    _run(
        [
            "uv",
            "venv",
            "--clear",
            "--python",
            NHT_PYTHON_VERSION,
            NHT_TRAINER_VENV_RELATIVE.as_posix(),
        ]
    )
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            trainer_python,
            "setuptools<81",
        ]
    )
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            trainer_python,
            "--torch-backend",
            NHT_TORCH_BACKEND,
            f"torch=={NHT_TORCH_VERSION}",
            f"torchvision=={NHT_TORCHVISION_VERSION}",
        ]
    )
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            trainer_python,
            "--no-build-isolation",
            "--no-cache",
            "--requirements",
            NHT_TRAINER_REQUIREMENTS_RELATIVE.as_posix(),
        ],
        environment=cuda_build_environment,
    )
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            trainer_python,
            "--no-build-isolation",
            "--no-cache",
            "--editable",
            f"{relative_root}/gsplat",
        ],
        environment=cuda_build_environment,
    )
    _run(
        [
            "uv",
            "run",
            "--python",
            trainer_python,
            "--no-project",
            NHT_ADAPTER_RELATIVE.as_posix(),
            "probe",
            "--trainer",
            NHT_TRAINER_RELATIVE.as_posix(),
        ]
    )
    _validate_nht_public_commands()
    click.echo(f"NHT trainer runtime is ready: {REPO_ROOT / NHT_TRAINER_VENV_RELATIVE}")


def _validate_nht_public_commands() -> None:
    """Check the same executable and PATH boundary for both setup modes."""
    tool_bin = _uv_tool_bin_directory()
    if tool_bin is None:
        raise click.ClickException(
            "NHT was installed, but `uv tool dir --bin` did not return a directory."
        )
    installed_commands = {
        command: tool_bin / command for command in NHT_PUBLIC_COMMANDS
    }
    missing_installed = [
        command
        for command, path in installed_commands.items()
        if not path.is_file() or not os.access(path, os.X_OK)
    ]
    if missing_installed:
        raise click.ClickException(
            "NHT installation did not publish its required public commands in "
            f"{tool_bin}: {', '.join(missing_installed)}."
        )

    missing_from_path = [
        command for command in NHT_PUBLIC_COMMANDS if shutil.which(command) is None
    ]
    if missing_from_path:
        raise click.ClickException(
            "NHT was installed, but its public commands are not on PATH: "
            f"{', '.join(missing_from_path)}. Add {tool_bin} to PATH (or run `uv tool "
            "update-shell` and restart the shell)."
        )

    mismatched = []
    for command, installed in installed_commands.items():
        discovered = shutil.which(command)
        if discovered is None:
            raise RuntimeError("Validated NHT command disappeared from PATH.")
        if Path(discovered).resolve() != installed.resolve():
            mismatched.append(f"{command}={discovered}")
    if mismatched:
        raise click.ClickException(
            "PATH resolves NHT commands outside the installed uv tool environment: "
            f"{', '.join(mismatched)} (expected directory: {tool_bin})."
        )

    click.echo("NHT public CLI is ready:")
    for command, installed in installed_commands.items():
        click.echo(f"  {command}: {installed}")


@click.command()
@click.option("--fix", is_flag=True, help="Apply Ruff's safe automatic fixes.")
@click.option(
    "--changed",
    is_flag=True,
    help="Check Python files changed from --base, including untracked files.",
)
@click.option(
    "--base",
    default=DEFAULT_BASE,
    show_default=True,
    help="Git revision used by --changed.",
)
@click.argument(
    "paths",
    nargs=-1,
    type=click.Path(exists=True, path_type=Path),
)
def lint(fix: bool, changed: bool, base: str, paths: tuple[Path, ...]) -> None:
    """Run Ruff on the source, tests, scripts, and developer commands.

    Without PATHS or --changed, also reject imports of repository names that do not exist.
    """
    if changed and paths:
        raise click.UsageError("PATHS and --changed cannot be used together.")
    selected = (
        _changed_python_files(base)
        if changed
        else tuple(str(path) for path in paths) or DEFAULT_LINT_PATHS
    )
    if not selected:
        click.echo("No changed Python files to lint.")
        return
    _run_lint(selected, fix=fix)
    if not changed and not paths:
        _run_import_check()


@click.command()
@click.option(
    "--all",
    "all_files",
    is_flag=True,
    help="Check the complete source and test trees, including existing debt.",
)
@click.option(
    "--cross-module",
    is_flag=True,
    help="Follow imports through src and tests, and report only names, attributes and arguments that do not match.",
)
@click.option(
    "--base",
    default=DEFAULT_BASE,
    show_default=True,
    help="Git revision used when neither PATHS, --all nor --cross-module is given.",
)
@click.argument(
    "paths",
    nargs=-1,
    type=click.Path(exists=True, path_type=Path),
)
def typecheck(
    all_files: bool, cross_module: bool, base: str, paths: tuple[Path, ...]
) -> None:
    """Run mypy on explicit paths or Python files changed from a Git base."""
    if all_files + cross_module + bool(paths) > 1:
        raise click.UsageError(
            "PATHS, --all and --cross-module cannot be used together."
        )
    if cross_module:
        _run_cross_module_typecheck()
        return
    if paths:
        selected = tuple(str(path) for path in paths)
    elif all_files:
        selected = DEFAULT_TYPECHECK_PATHS
    else:
        selected = _changed_python_files(base)
    if not selected:
        click.echo("No changed Python files to type-check.")
        return
    _run_typecheck(selected)


@click.command(context_settings={"ignore_unknown_options": True})
@click.option(
    "--all",
    "include_environmental",
    is_flag=True,
    help="Include tests marked local_data, cuda or postgres.",
)
@click.option(
    "--unit-ci", is_flag=True, help="Select and audit the complete CPU unit suite."
)
@click.option("--coverage", is_flag=True, help="Collect coverage for src/.")
@click.option(
    "--serial",
    is_flag=True,
    help="Disable the repository's default pytest-xdist parallelism.",
)
@click.argument("pytest_args", nargs=-1, type=click.UNPROCESSED)
def test(
    include_environmental: bool,
    unit_ci: bool,
    coverage: bool,
    serial: bool,
    pytest_args: tuple[str, ...],
) -> None:
    """Run pytest, forwarding remaining arguments directly to pytest."""
    if unit_ci and include_environmental:
        raise click.UsageError("--unit-ci and --all are mutually exclusive.")
    if not unit_ci and not include_environmental:
        click.echo(f"Excluding pytest markers: {CI_MARKER_EXPRESSION}")
    _run(
        _pytest_command(
            include_environmental=include_environmental,
            unit_ci=unit_ci,
            coverage=coverage,
            serial=serial,
            extra_args=pytest_args,
        ),
        environment={**os.environ, "CUDA_VISIBLE_DEVICES": ""} if unit_ci else None,
    )


@click.command()
@click.option("--profile", type=click.Choice(("dev-cpu", "dev-gpu", "scene")), help="Defaults to the saved profile.")
@click.option("--cuda-home", type=click.Path(path_type=Path), help="CUDA toolkit for the scene profile.")
@click.option("--cuda-arch", help="Target CUDA architecture list for the scene profile.")
@click.option("--strict", is_flag=True, help="Treat optional-tool warnings as failures.")
def doctor(profile: str | None, cuda_home: Path | None, cuda_arch: str | None, strict: bool) -> None:
    """Check the selected environment without syncing or installing anything."""
    sys.dont_write_bytecode = True
    from src.tennis_scene.installation_cli import diagnose

    results = diagnose(REPO_ROOT, profile, cuda_home=cuda_home, cuda_arch=cuda_arch)
    symbols = {"ok": "OK", "warning": "WARN", "error": "ERROR"}
    colors = {"ok": "green", "warning": "yellow", "error": "red"}
    for result in results:
        click.secho(f"{symbols[result.status]:>5}  {result.label}: {result.detail}", fg=colors[result.status])
    failures = sum(result.status == "error" or (strict and result.status == "warning") for result in results)
    if failures:
        raise click.ClickException(f"{failures} environment check(s) failed")
