"""Setup and diagnostic entry points for a checkout's locked environment."""

from __future__ import annotations

import argparse
import importlib.util
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from src.utils.cuda_setup import check_driver

PROFILES = ("dev-cpu", "dev-gpu", "scene")
PROFILE_FILE = ".venv/.tennis-lab-profile"


@dataclass(frozen=True)
class Diagnostic:
    label: str
    detail: str
    status: Literal["ok", "warning", "error"] = "ok"


@dataclass(frozen=True)
class TorchBuild:
    version: str
    cuda: str | None

    def matches(self, profile: str) -> bool:
        if profile == "dev-cpu":
            return self.cuda is None and self.version.endswith("+cpu")
        return self.cuda is not None


def write_text_atomic(path: Path, content: str) -> None:
    with NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class SetupLog:
    repo: Path
    directory: Path

    def run(
        self,
        name: str,
        command: Sequence[str],
        *,
        environment: Mapping[str, str] | None = None,
    ) -> Path:
        log = self.directory / f"{name}.log"
        print(f"[{name}] {shlex.join(command)} (log {log})", flush=True)
        with log.open("w", encoding="utf-8") as output:
            result = subprocess.run(
                command,
                cwd=self.repo,
                env=environment,
                stdout=output,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode:
            raise RuntimeError(f"{name} exited {result.returncode}; see {log}.")
        return log


def _saved_profile(repo: Path) -> str | None:
    path = repo / PROFILE_FILE
    if path.is_symlink():
        raise RuntimeError(f"Profile record is a symlink: {path}")
    try:
        profile = path.read_text(encoding="utf-8").removesuffix("\n")
    except FileNotFoundError:
        return None
    if profile not in PROFILES:
        raise RuntimeError(
            f"Invalid profile in {path}. Run spin setup with an explicit --profile."
        )
    return profile


def _diagnose_development(
    repo: Path, profile: str
) -> tuple[list[Diagnostic], TorchBuild | None]:
    results = []
    actual = Path(sys.prefix).resolve()
    expected = (repo / ".venv").resolve()
    results.append(
        Diagnostic("Virtual environment", str(actual))
        if actual == expected
        else Diagnostic(
            "Virtual environment",
            f"using {actual}; run with {repo / '.venv/bin/python'}",
            "error",
        )
    )
    version = (repo / ".python-version").read_text(encoding="utf-8").strip()
    actual_version = sys.version.split()[0]
    version_status: Literal["ok", "error"] = (
        "ok"
        if actual_version == version or actual_version.startswith(f"{version}.")
        else "error"
    )
    results.append(
        Diagnostic(
            "Python", f"{actual_version} (checkout pin {version})", version_status
        )
    )
    for command in ("git", "uv"):
        location = shutil.which(command)
        results.append(
            Diagnostic(command, location)
            if location
            else Diagnostic(
                command,
                "not found on PATH; see docs/installation/README.md#requirements",
                "error",
            )
        )
    lock = repo / "uv.lock"
    results.append(
        Diagnostic("Lockfile", str(lock))
        if lock.is_file()
        else Diagnostic("Lockfile", f"missing: {lock}", "error")
    )
    for module in ("spin", "pytest", "ruff", "mypy", "pre_commit"):
        results.append(
            Diagnostic(module, "available")
            if importlib.util.find_spec(module)
            else Diagnostic(
                module,
                f"missing; run bash .spin/bootstrap.sh --profile {profile}",
                "error",
            )
        )
    try:
        import torch

        build = TorchBuild(str(torch.__version__), torch.version.cuda)
    except (ImportError, OSError, RuntimeError) as error:
        results.append(
            Diagnostic(
                "PyTorch",
                f"{error}; run bash .spin/bootstrap.sh --profile {profile}",
                "error",
            )
        )
        return results, None
    results.append(Diagnostic("PyTorch", f"{build.version}, CUDA build={build.cuda}"))
    return results, build


def _backend_check(build: TorchBuild, profile: str) -> Diagnostic:
    detail = f"{build.version} (CUDA build={build.cuda})"
    if build.matches(profile):
        return Diagnostic("Torch backend", f"{profile}: {detail}")
    return Diagnostic(
        "Torch backend",
        f"{profile} requires a different backend; found {detail}. "
        f"Run bash .spin/bootstrap.sh --profile {profile}.",
        "error",
    )


def _driver_diagnostic(build: TorchBuild | None) -> Diagnostic:
    try:
        return Diagnostic("NVIDIA driver", check_driver(build.cuda if build else None))
    except RuntimeError as error:
        return Diagnostic("NVIDIA driver", str(error), "error")


def diagnose(
    repo: Path,
    requested: str | None,
    *,
    cuda_home: Path | None,
    cuda_arch: str | None,
) -> list[Diagnostic]:
    try:
        saved = _saved_profile(repo)
    except (OSError, RuntimeError, ValueError) as error:
        return [Diagnostic("Profile", str(error), "error")]
    profile = requested or saved
    if profile is None:
        return [
            Diagnostic(
                "Profile",
                "no saved profile; pass --profile dev-cpu, --profile dev-gpu or --profile scene",
                "error",
            )
        ]
    if profile != "scene" and (cuda_home is not None or cuda_arch is not None):
        return [
            Diagnostic(
                "Profile",
                "--cuda-home and --cuda-arch require --profile scene",
                "error",
            )
        ]

    checks, build = _diagnose_development(repo, profile)
    results = [Diagnostic("Profile", f"{profile} (saved: {saved or 'none'})"), *checks]
    if build is not None:
        results.append(_backend_check(build, profile))
        if saved and saved != profile and not build.matches(saved):
            results.append(_backend_check(build, saved))
    if profile != "dev-cpu":
        results.append(_driver_diagnostic(build))
    if profile == "scene":
        from src.tennis_scene.installation import diagnose_scene

        results.extend(
            diagnose_scene(repo, build, cuda_home=cuda_home, cuda_arch=cuda_arch)
        )
    else:
        if not shutil.which("ffmpeg"):
            results.append(Diagnostic("ffmpeg", "optional for video tests", "warning"))
    if not shutil.which("rclone"):
        results.append(
            Diagnostic("rclone", "optional for Google Drive workflows", "warning")
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--no-hooks", action="store_true")
    parser.add_argument("--assets-from", type=Path)
    parser.add_argument("--cuda-home", type=Path)
    parser.add_argument("--cuda-arch")
    args = parser.parse_args()
    repo = Path.cwd().resolve()
    log = SetupLog(repo, args.logs)
    try:
        checks, build = _diagnose_development(repo, args.profile)
        if build is not None:
            checks.append(_backend_check(build, args.profile))
        errors = [
            f"{check.label}: {check.detail}"
            for check in checks
            if check.status == "error"
        ]
        if errors or build is None:
            raise RuntimeError("\n".join(errors))
        write_text_atomic(repo / PROFILE_FILE, args.profile + "\n")
        print(
            f"[environment] {sys.prefix}: torch {build.version}, CUDA build={build.cuda}",
            flush=True,
        )

        if not args.no_hooks:
            try:
                python = str((repo / ".venv").resolve() / "bin/python")
                log.run("git-hook", [python, "-m", "pre_commit", "install"])
            except RuntimeError as error:
                raise RuntimeError(
                    f"{error} Fix the hook configuration or retry with --no-hooks."
                ) from error

        if args.profile != "dev-cpu":
            driver = _driver_diagnostic(build)
            if driver.status == "error":
                raise RuntimeError(driver.detail)
            print(f"[driver] {driver.detail}", flush=True)
        if args.profile == "scene":
            from src.tennis_scene.installation import prepare_scene

            prepare_scene(
                log,
                build,
                assets_from=args.assets_from,
                cuda_home=args.cuda_home,
                cuda_arch=args.cuda_arch,
            )
        else:
            print(f"Ready for {args.profile} development.")
    except (OSError, RuntimeError, ValueError) as error:
        print(f"setup: {error}\nLogs: {log.directory}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
