"""Dispatch Spin setup and doctor for development and standard scene profiles."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from src.utils.checkout_setup import (
    Diagnostic,
    SetupLog,
    TorchBuild,
    diagnose_cuda,
    diagnose_development,
    diagnose_lockfile,
    write_text_atomic,
)

PROFILES = ("dev-cpu", "dev-gpu", "scene")
PROFILE_FILE = ".venv/.tennis-lab-profile"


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


def _backend_check(build: TorchBuild, profile: str) -> Diagnostic:
    detail = f"{build.version} (CUDA build={build.cuda})"
    if build.matches(cuda=profile != "dev-cpu"):
        return Diagnostic("Torch backend", f"{profile}: {detail}")
    return Diagnostic(
        "Torch backend",
        f"{profile} requires a different backend; found {detail}. "
        f"Run bash .spin/bootstrap.sh --profile {profile}.",
        "error",
    )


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

    checks, build = diagnose_development(repo, profile)
    results = [Diagnostic("Profile", f"{profile} (saved: {saved or 'none'})"), *checks]
    if build is not None:
        results.append(_backend_check(build, profile))
        if saved and saved != profile and not build.matches(cuda=saved != "dev-cpu"):
            results.append(_backend_check(build, saved))
    if shutil.which("uv") is not None:
        results.append(diagnose_lockfile(repo))
    if profile != "dev-cpu":
        results.extend(diagnose_cuda(build))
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
    for command in ("nht-reconstruct", "nht-render"):
        if not shutil.which(command):
            results.append(
                Diagnostic(
                    command,
                    "optional for synthetic scenes; run spin setup-nht",
                    "warning",
                )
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
        checks, build = diagnose_development(repo, args.profile)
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
            gpu_checks = diagnose_cuda(build)
            for check in gpu_checks:
                print(f"[{check.label}] {check.detail}", flush=True)
            if any(check.status == "error" for check in gpu_checks):
                raise RuntimeError(
                    "CUDA diagnostics failed. Resolve the reported issues and run setup again."
                )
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
