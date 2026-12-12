"""Prepare and diagnose the published scene pipeline in a synced checkout."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from tempfile import mkdtemp

from src.tennis_scene.installation_assets import (
    install_local_assets,
    missing_local_assets,
)
from src.utils.checkout_setup import Diagnostic, SetupLog, TorchBuild, write_text_atomic
from src.utils.configuration import PathResolver, PathRole, RuntimePathRoots
from src.utils.cuda_setup import CudaToolkit, select_toolkit

SCENE_ENV = Path(".spin/scene.env")
SUBMODULES = ("third_party/DINO", "third_party/dinov3")
DINO_BINARY = "MultiScaleDeformableAttention.so"
_SHARED_BINARY = "tennis_lab_compressed_time_local_cuda.so"
_DINO_SOURCE_PARTS = ("DINO", "models", "dino", "ops", "src")
_BUILD_SOURCES = (
    "pyproject.toml",
    "setup.py",
    "scripts/build_dino_extension.sh",
    "src/utils/configuration/operations.py",
    "src/utils/models/components/ops/build.py",
    "src/utils/models/components/ops/compressed_time_local/bindings.cpp",
    "src/utils/models/components/ops/compressed_time_local/kernels.cu",
)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "--no-optional-locks", *args],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(
            f"git {shlex.join(args)}: {result.stderr.strip() or 'failed'}"
        )
    return result.stdout


def _pinned_submodules(repo: Path) -> dict[str, str]:
    pins = {}
    for line in _git(repo, "ls-tree", "HEAD", "--", *SUBMODULES).splitlines():
        identity, path = line.split("\t", 1)
        mode, kind, commit = identity.split()
        if mode == "160000" and kind == "commit":
            pins[path] = commit
    if tuple(sorted(pins)) != SUBMODULES:
        raise RuntimeError(f"HEAD must pin gitlinks for {', '.join(SUBMODULES)}")
    return pins


def _check_submodules(repo: Path, *, allow_uninitialized: bool = False) -> list[str]:
    if staged := _git(
        repo,
        "diff",
        "--cached",
        "--name-only",
        "--ignore-submodules=none",
        "HEAD",
        "--",
        *SUBMODULES,
    ):
        raise RuntimeError(
            f"Scene submodule gitlinks differ from HEAD in the index: {', '.join(staged.splitlines())}. "
            "Save any staged changes and restore the pinned gitlinks before setup."
        )
    pins = _pinned_submodules(repo)
    statuses = {}
    for line in _git(repo, "submodule", "status", "--", *SUBMODULES).splitlines():
        commit, path, *_ = line[1:].split(maxsplit=2)
        statuses[path] = (line[0], commit)
    pending, errors = [], []
    for path in SUBMODULES:
        pin = pins[path]
        state, commit = statuses.get(path, ("?", "unknown"))
        if state == "-" and commit == pin:
            target = repo / path
            if target.exists() and (not target.is_dir() or any(target.iterdir())):
                errors.append(
                    f"{path} is uninitialized and its destination is occupied. Save those files before setup."
                )
            elif allow_uninitialized:
                pending.append(path)
            else:
                errors.append(
                    f"{path} is uninitialized at pinned commit {pin}. Run scene setup."
                )
            continue
        if state != " " or commit != pin:
            problem = f"checked-out commit {commit} differs from gitlink {pin}"
        elif changes := _git(
            repo,
            "-C",
            path,
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--ignore-submodules=none",
        ):
            problem = f"working tree or index has changes:\n{changes.rstrip()}"
        else:
            continue
        errors.append(
            f"{path}: {problem}. Save local changes and commits, then run "
            f"`git -C {path} switch --detach {pin}` and retry scene setup."
        )
    if errors:
        raise RuntimeError("\n".join(errors))
    return pending


def _prepare_submodules(log: SetupLog) -> None:
    pending = _check_submodules(log.repo, allow_uninitialized=True)
    if pending:
        log.run(
            "submodules",
            ["git", "submodule", "update", "--init", "--checkout", "--", *pending],
        )
        _check_submodules(log.repo)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _build_inputs(
    repo: Path, torch: TorchBuild, toolkit: CudaToolkit
) -> dict[str, object]:
    resolver = PathResolver(
        RuntimePathRoots(
            project_root=repo,
            data_root=repo,
            checkpoint_root=repo,
            artifact_root=repo,
            output_root=repo,
            cache_root=repo,
            external_asset_root=(repo / "third_party").resolve(),
        )
    )
    source = resolver.resolve(PathRole.EXTERNAL_ASSET, *_DINO_SOURCE_PARTS)
    relative_files = sorted(
        path.relative_to(source) for path in source.rglob("*") if path.is_file()
    )
    # Preserve the repository-relative manifest keys when reading through a shared root.
    source_prefix = "/".join(("third_party", *_DINO_SOURCE_PARTS))
    dino_sources = {
        f"{source_prefix}/{path.as_posix()}": _digest(
            resolver.resolve_beneath(PathRole.EXTERNAL_ASSET, source, path)
        )
        for path in relative_files
    }
    if not dino_sources:
        raise RuntimeError(f"Missing DINO extension sources under {source}")
    return {
        "dino_gitlink": _pinned_submodules(repo)[SUBMODULES[0]],
        "sources": {
            **{path: _digest(repo / path) for path in _BUILD_SOURCES},
            **dino_sources,
        },
        "torch": torch.version,
        "torch_cuda": torch.cuda,
        "nvcc": toolkit.nvcc_version,
        "nvcc_sha256": _digest(toolkit.home / "bin/nvcc"),
        "cuda_home": str(toolkit.home),
        "cuda_arch": toolkit.arch,
    }


def _binaries(build: Path) -> dict[str, str]:
    return {
        name: _digest(build / "lib" / name) for name in (DINO_BINARY, _SHARED_BINARY)
    }


def _recorded_build(
    build: Path, repo: Path, inputs: dict[str, object]
) -> dict[str, object]:
    path = build / "build.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError(f"Expected an object in {path}")
    environment = record.get("environment", {})
    config = record.get("config", {})
    nvcc = record.get("nvcc")
    if (
        not isinstance(environment, dict)
        or not isinstance(config, dict)
        or not isinstance(config.get("paths"), dict)
        or config["paths"].get("project_root") != str(repo)
        or config["paths"].get("output_root") != str(build)
        or environment.get("CUDA_HOME") != inputs["cuda_home"]
        or environment.get("TORCH_CUDA_ARCH_LIST") != inputs["cuda_arch"]
        or not isinstance(nvcc, str)
        or nvcc.strip() != inputs["nvcc"]
        or any(record.get(key) != inputs[key] for key in ("torch", "torch_cuda"))
    ):
        raise ValueError(f"Build toolchain or checkout differs in {path}")
    return record


def _require_build_match(build: Path, repo: Path, inputs: dict[str, object]) -> None:
    record = _recorded_build(build, repo, inputs)
    if record.get("setup_inputs") != inputs or record.get(
        "setup_binaries"
    ) != _binaries(build):
        raise ValueError(
            f"Build inputs or binaries differ in {build}; rerun scene setup."
        )


def _extension_environment(build: Path | None) -> dict[str, str]:
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for name in ("PYTHONPATH", "PYTHONHOME", "TENNIS_LAB_DINO_EXTENSION"):
        environment.pop(name, None)
    if build is not None:
        environment.update(
            PYTHONPATH=str(build / "lib"),
            TENNIS_LAB_DINO_EXTENSION=str(build / "lib" / DINO_BINARY),
        )
    return environment


def _validate_extension(log: SetupLog, build: Path) -> None:
    code = (
        "from pathlib import Path; import os; "
        "from src.submodules.models import validate_dino_extension; "
        "from src.utils.models.components.ops import require_compressed_time_local_cuda_extension; "
        "dino = validate_dino_extension(); print(dino); "
        "shared = Path(require_compressed_time_local_cuda_extension().__file__).resolve(); print(shared); "
        "assert shared.parent == Path(os.environ['PYTHONPATH'])"
    )
    log.run(
        f"validate-dino-{build.name}",
        [str(log.repo / ".venv/bin/python"), "-B", "-c", code],
        environment=_extension_environment(build),
    )


def ensure_dino_build(log: SetupLog, torch: TorchBuild, toolkit: CudaToolkit) -> Path:
    """Select a verified build or make a fresh one while preserving prior outputs."""
    repo: Path = log.repo
    inputs = _build_inputs(repo, torch, toolkit)
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
    root = (repo / "outputs/dino_extension").resolve()
    root.mkdir(parents=True, exist_ok=True)
    for candidate in sorted(root.glob(f"{key}-*")):
        if candidate.is_symlink() or not candidate.is_dir():
            continue
        try:
            _require_build_match(candidate, repo, inputs)
            _validate_extension(log, candidate)
        except (OSError, RuntimeError, ValueError) as error:
            print(f"[dino] Skipping {candidate}: {error}", flush=True)
        else:
            print(f"[dino] Reusing {candidate}", flush=True)
            return candidate

    build = Path(mkdtemp(dir=root, prefix=f"{key}-"))
    environment = {
        **_extension_environment(None),
        "CUDA_HOME": str(toolkit.home),
        "TORCH_CUDA_ARCH_LIST": toolkit.arch,
    }
    log.run(
        "build-dino",
        ["bash", "scripts/build_dino_extension.sh", str(repo), str(build)],
        environment=environment,
    )
    _validate_extension(log, build)
    if _build_inputs(repo, torch, toolkit) != inputs:
        raise RuntimeError(
            "DINO build inputs changed during compilation; rerun scene setup."
        )
    record = _recorded_build(build, repo, inputs)
    record.update(setup_inputs=inputs, setup_binaries=_binaries(build))
    write_text_atomic(
        build / "build.json", json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    return build


def _render_scene_env(build: Path) -> str:
    environment = {
        "PYTHONPATH": build / "lib",
        "TENNIS_LAB_DINO_EXTENSION": build / "lib" / DINO_BINARY,
    }
    return "".join(
        f"export {key}={shlex.quote(str(value))}\n"
        for key, value in environment.items()
    )


def _selected_build(repo: Path) -> Path:
    path = repo / SCENE_ENV
    content = path.read_text(encoding="utf-8")
    exports = shlex.split(content)
    if len(exports) != 4 or not exports[-1].startswith("TENNIS_LAB_DINO_EXTENSION="):
        raise ValueError(f"Unrecognized scene environment in {path}")
    binary = Path(exports[-1].partition("=")[2])
    build = binary.parent.parent
    root = (repo / "outputs/dino_extension").resolve()
    if (
        not binary.is_absolute()
        or build.parent != root
        or build.resolve() != build
        or content != _render_scene_env(build)
    ):
        raise ValueError(f"Unexpected build path in {path}: {binary}")
    return build


def _preflight_command(repo: Path) -> list[str]:
    return [
        str(repo / ".venv/bin/python"),
        "-B",
        "-m",
        "src.tennis_scene.scripts.preflight",
        "event_detection.method=rule",
        "hydra.run.dir=.",
        "hydra/job_logging=disabled",
        "hydra/hydra_logging=disabled",
    ]


def _scene_tools() -> list[Diagnostic]:
    return [
        Diagnostic(
            command,
            "not found on PATH. On Ubuntu install build-essential, ninja-build and ffmpeg.",
            "error",
        )
        for command in ("c++", "ninja", "ffmpeg")
        if not shutil.which(command)
    ]


def prepare_scene(
    log: SetupLog,
    torch: TorchBuild,
    *,
    assets_from: Path | None,
    cuda_home: Path | None,
    cuda_arch: str | None,
) -> None:
    repo = log.repo
    tool_errors = _scene_tools()
    if tool_errors:
        raise RuntimeError(
            "\n".join(f"{item.label}: {item.detail}" for item in tool_errors)
        )
    toolkit = select_toolkit(torch.cuda, cuda_home=cuda_home, cuda_arch=cuda_arch)
    print(f"[toolkit] {toolkit.detail}", flush=True)
    _prepare_submodules(log)
    print(f"[local-assets] Verifying files for {repo / 'ckpt'}", flush=True)
    receipts = install_local_assets(repo / "ckpt", assets_from)
    receipt_path = log.directory / "local-assets.json"
    write_text_atomic(receipt_path, json.dumps(receipts, indent=2) + "\n")
    print(
        f"[local-assets] Copied {len(receipts)} file(s); verified all third-party assets. Receipts: {receipt_path}",
        flush=True,
    )

    log.run("ffmpeg", ["ffmpeg", "-version"])
    _check_submodules(repo)
    build = ensure_dino_build(log, torch, toolkit)
    python = str(repo / ".venv/bin/python")
    log.run(
        "published-weights",
        [
            python,
            "-m",
            "src.utils.model_weights",
            "--checkpoint-root",
            str(repo / "ckpt"),
        ],
    )
    log.run(
        "published-sample",
        [python, "-m", "src.utils.sample_dataset", "--data-root", str(repo / "data")],
    )
    log.run(
        "tensorrt-engines",
        [python, "-B", "-m", "src.tennis_scene.scripts.tensorrt", "prepare"],
    )
    preflight = log.run(
        "preflight", _preflight_command(repo), environment=_extension_environment(build)
    )
    environment_file = repo / SCENE_ENV
    write_text_atomic(environment_file, _render_scene_env(build))
    print(
        f"Scene preparation complete. Preflight status=ok (log {preflight}). Scene reconstruction was not run.\n"
        f"In a new shell: source {shlex.quote(str(environment_file))}",
        flush=True,
    )


def diagnose_scene(
    repo: Path,
    torch: TorchBuild | None,
    *,
    cuda_home: Path | None,
    cuda_arch: str | None,
) -> list[Diagnostic]:
    results = _scene_tools()
    toolkit = None
    try:
        toolkit = select_toolkit(
            torch.cuda if torch else None, cuda_home=cuda_home, cuda_arch=cuda_arch
        )
        results.append(Diagnostic("CUDA toolkit", toolkit.detail))
    except (OSError, RuntimeError) as error:
        results.append(Diagnostic("CUDA toolkit", str(error), "error"))
    try:
        _check_submodules(repo)
        results.append(Diagnostic("Scene submodules", ", ".join(SUBMODULES)))
    except (OSError, RuntimeError) as error:
        results.append(Diagnostic("Scene submodules", str(error), "error"))
    build = None
    try:
        selected = _selected_build(repo)
        if toolkit is not None and torch is not None and torch.cuda is not None:
            _require_build_match(selected, repo, _build_inputs(repo, torch, toolkit))
        build = selected
        results.append(Diagnostic("Scene environment", str(repo / SCENE_ENV)))
    except (OSError, RuntimeError, ValueError) as error:
        results.append(
            Diagnostic("Scene environment", f"{error}. Run scene setup.", "error")
        )
    if errors := missing_local_assets(repo / "ckpt"):
        results.append(Diagnostic("Third-party assets", "\n".join(errors), "error"))
    if torch is None:
        return results
    preflight = subprocess.run(
        _preflight_command(repo),
        cwd=repo,
        env=_extension_environment(build),
        capture_output=True,
        check=False,
        text=True,
    )
    if preflight.returncode == 0:
        results.append(Diagnostic("Preflight", "status=ok; no inference executed"))
    else:
        detail = (preflight.stdout + preflight.stderr).strip()
        try:
            report = json.loads(preflight.stdout)
            detail = "\n".join(
                f"{item['name']}: {item['detail']}"
                for item in report["checks"]
                if item["status"] != "ok"
            )
        except (ValueError, KeyError, TypeError):
            pass
        results.append(
            Diagnostic("Preflight", f"exit {preflight.returncode}\n{detail}", "error")
        )
    return results
