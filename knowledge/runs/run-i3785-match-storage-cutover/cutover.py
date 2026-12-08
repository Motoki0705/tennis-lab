"""Preview the approved two-stage match storage cutover. Apply only as the operator."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from storage_tier.filesystem import (
    fd_mount_id,
    real_directory,
    real_directory_handle,
    rename,
    snapshot,
    stamp,
)

MULTIVIEW = Path("data/tennis_multiview")
MATCH = MULTIVIEW / "matches/match_001"
RAW = MULTIVIEW / "raw/meiji_4cam"
PROCESSED = MULTIVIEW / "processed/meiji_4cam"
BENCHMARKS = PROCESSED / "benchmarks"
OUTCOME = PROCESSED / "point_outcome_gt"
RETAINED = Path("data/tennis_multiview_linux_retained")
ARCHIVE = Path("archive/tennis-recordings")

RECORDINGS = {
    MULTIVIEW / "raw/meiji_3cam": 21,
    MULTIVIEW / "raw/tennis_clip": 1,
    MULTIVIEW / "raw/tennis_clip_source": 1,
    MULTIVIEW / "processed/meiji_3cam": 592,
    MULTIVIEW / "processed/meiji_3cam.tar": 1,
    MULTIVIEW / "processed/tennis_clip": 7,
    MULTIVIEW / "processed/tennis_clip_source": 58,
}
STAGE2_D_FILES = {
    RAW: 6,
    PROCESSED / "dataset": 829,
    PROCESSED / "projects.json": 1,
}
STAGE2_E_FILES = {
    RAW: 6,
    PROCESSED / "dataset": 346,
    PROCESSED / "projects.json": 1,
    BENCHMARKS / ".multiview-v3-555a246aa": 18927,
    BENCHMARKS / ".multiview-v3-59a62db3c": 18927,
    BENCHMARKS / ".multiview-v3-cba442a2d": 18927,
    BENCHMARKS / ".multiview-v5-before-p2786-round1": 21413,
    BENCHMARKS / "multiview-player-evaluation-v1": 67,
    BENCHMARKS / "multiview-v1": 16616,
    BENCHMARKS / "multiview-v2": 16443,
    BENCHMARKS / "multiview-v3": 18927,
    BENCHMARKS / "multiview-v4": 21342,
    BENCHMARKS / "multiview-v5": 21413,
    BENCHMARKS / "multiview-v6": 14959,
    BENCHMARKS / "multiview-v6-identity": 5,
}
STAGE2_D_EMPTY = (PROCESSED, MULTIVIEW / "raw", MULTIVIEW / "processed")
STAGE2_E_EMPTY = (BENCHMARKS, *STAGE2_D_EMPTY)

LEGACY_READERS = (
    r"tennis_multiview/(?:raw|processed)/|benchmarks/[.]?multiview-"
    r"|tennis_multiview_benchmark_v1|\bpublished_clip(?:_id)?\b"
    r"|\b(?:meiji_3cam\.tar|clip_000-068_ball_events(?:_v2)?)\b"
)
SFT_OLD_RECORDING_LOOKUP = r'within\(\s*meiji_raw,\s*f"\{key\}\.mp4"\)'
WIDE_OLD_GT_OPTION = r'\bpinned\["gt_dirs"\]'
# Known fixtures only. A new line containing a legacy reference remains visible.
FIXTURE_REFERENCES = {
    "tests/integration/agents_ops/test_storage_resident_data.py": {
        '"resident_units": ["data/smplx", "data/tennis_multiview/raw/meiji_4cam"],',
        'assert config.residents == ("data/smplx", "data/tennis_multiview/raw/meiji_4cam")',
        '"path", ["data/smplx", "data/tennis_multiview/processed/meiji_4cam"]',
        'path = "data/tennis_multiview/raw/meiji_4cam"',
        'other = "data/tennis_multiview/raw/external_recording"',
        'relative = "data/tennis_multiview/processed/external_recording.tar"',
    },
    "tests/integration/utils/configuration/test_storage_references.py": {
        'relative = "data/tennis_multiview/processed/external_recording.tar"',
    },
}


@dataclass(frozen=True)
class Volume:
    name: str
    root: Path
    mount: Path


def git_output(checkout: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(checkout), *args], text=True
    ).strip()


def volumes(checkout: Path, mirror_mount: Path) -> tuple[Volume, Volume]:
    root = Path(
        git_output(checkout, "rev-parse", "--path-format=absolute", "--git-common-dir")
    ).parent
    mount = mirror_mount.resolve(strict=True)
    if not mount.is_mount() or mount == Path("/"):
        raise ValueError("E のマウントポイントを指定してください")
    d = Volume("D", root, root)
    e = Volume("E", mount / root.relative_to("/"), mount)
    if d.root.stat().st_dev == e.root.stat().st_dev:
        raise ValueError("作業ディスクと保管ディスクが同じデバイスです")
    for volume in d, e:
        real_directory(volume.root / MULTIVIEW, volume.mount)
    return d, e


def old_path(path: Path) -> Path:
    allowed = any(
        path.is_relative_to(root)
        for root in (
            RETAINED,
            MULTIVIEW / "raw",
            MULTIVIEW / "processed",
        )
    )
    if path.is_absolute() or ".." in path.parts or not allowed:
        raise ValueError(f"旧配置の境界外です: {path}")
    return path


def file_stat(volume: Volume, path: Path) -> os.stat_result:
    absolute = volume.root / old_path(path)
    mount_id = real_directory(absolute.parent, volume.mount)
    fd = os.open(absolute, os.O_PATH | os.O_NOFOLLOW)
    try:
        if fd_mount_id(fd) != mount_id:
            raise ValueError(f"{volume.name} の別マウントです: {path}")
        return os.fstat(fd)
    finally:
        os.close(fd)


def target_entries(volume: Volume, path: Path) -> dict[str, dict[str, Any]]:
    """Read the fixed target without following links or crossing mounts."""
    state = file_stat(volume, path)
    if stat.S_ISREG(state.st_mode):
        return {".": stamp(state)}
    if not stat.S_ISDIR(state.st_mode):
        raise ValueError(f"通常ファイルまたはディレクトリを指定してください: {path}")
    tree = snapshot(volume.root / path)
    root = tree.entries["."]
    if (root["dev"], root["ino"]) != (state.st_dev, state.st_ino):
        raise ValueError(f"{volume.name} の対象のinodeが変化しました: {path}")
    return tree.entries


def require_file_count(volume: Volume, path: Path, count: int, expected: int) -> None:
    if count != expected:
        raise ValueError(
            f"{volume.name} {path} のファイル数が変化しました ({count} != {expected})"
        )


def volume_plan(
    volume: Volume, targets: dict[Path, int], *, announce: bool = True
) -> tuple[Counter[tuple[int, int]], dict[tuple[int, int], tuple[int, int]]]:
    names: Counter[tuple[int, int]] = Counter()
    inodes: dict[tuple[int, int], tuple[int, int]] = {}
    logical = 0
    for path, expected in targets.items():
        count = 0
        readonly_dirs = 0
        for entry in target_entries(volume, path).values():
            if entry["kind"] == "dir":
                readonly_dirs += int((entry["mode"] & stat.S_IWUSR) == 0)
                continue
            key = entry["dev"], entry["ino"]
            identity = entry["nlink"], entry["blocks"] * 512
            if inodes.setdefault(key, identity) != identity:
                raise ValueError(f"計測中にファイルが変化しました: {path}")
            names[key] += 1
            logical += entry["size"]
            count += 1
        require_file_count(volume, path, count, expected)
        if announce:
            print(
                f"DELETE {volume.name}: {path} "
                f"[{count} files, dirs_without_owner_write={readonly_dirs}]",
                flush=True,
            )
    if any(names[key] > nlink for key, (nlink, _) in inodes.items()):
        raise ValueError("対象の列挙が重複したか、計測中にリンク数が変化しました")
    if announce:
        footprint = sum(blocks for _, blocks in inodes.values())
        reclaimed = sum(
            blocks for key, (nlink, blocks) in inodes.items() if names[key] == nlink
        )
        print(
            f"ALLOCATED {volume.name}: files={names.total()} logical_bytes={logical} "
            f"unique_bytes={footprint} retained_bytes={footprint - reclaimed} reclaim_bytes={reclaimed}",
            flush=True,
        )
    return names, inodes


def check_link(volume: Volume, path: Path, target: Path) -> None:
    if (
        not stat.S_ISLNK(file_stat(volume, path).st_mode)
        or (volume.root / path).readlink() != target
    ):
        raise ValueError(
            f"{volume.name} の旧リンクが予定の参照先を指していません: {path}"
        )


def archive_destination(e: Volume, path: Path) -> Path:
    return e.root / ARCHIVE / old_path(path).relative_to(MULTIVIEW)


def retained_aliases(e: Volume) -> tuple[list[Path], list[Path]]:
    directories, links = [], []
    for directory, children, files in os.walk(e.root / RETAINED, followlinks=False):
        parent = Path(directory)
        real_directory(parent, e.mount)
        directories.append(parent)
        for child in children:
            real_directory(parent / child, e.mount)
        for filename in files:
            entry = parent / filename
            rel = entry.relative_to(e.root / RETAINED)
            original = MULTIVIEW / rel
            if not rel.is_relative_to("raw/meiji_3cam") or not stat.S_ISREG(
                file_stat(e, original).st_mode
            ):
                raise ValueError("旧別名ツリーに一覧外の参照が含まれます")
            check_link(e, entry.relative_to(e.root), e.root / original)
            links.append(entry)
    if len(links) != 11:
        raise ValueError("旧別名ツリーのリンク数が変化しました")
    return directories, links


def add_owner_write(volume: Volume, path: Path, identity: tuple[int, int]) -> None:
    with real_directory_handle(volume.root / old_path(path), volume.mount) as (fd, _):
        info = os.fstat(fd)
        if (info.st_dev, info.st_ino) != identity:
            raise ValueError(f"{volume.name} のディレクトリのinodeが変化しました: {path}")
        if not (info.st_mode & stat.S_IWUSR):
            os.fchmod(fd, stat.S_IMODE(info.st_mode) | stat.S_IWUSR)


def delete_files(volume: Volume, targets: dict[Path, int]) -> None:
    for path, expected in targets.items():
        target = volume.root / old_path(path)
        entries = target_entries(volume, path)
        count = sum(entry["kind"] == "file" for entry in entries.values())
        require_file_count(volume, path, count, expected)
        for name, entry in entries.items():
            if entry["kind"] == "dir" and not (entry["mode"] & stat.S_IWUSR):
                add_owner_write(volume, path / name, (entry["dev"], entry["ino"]))
        root = entries["."]
        with real_directory_handle(target.parent, volume.mount) as (parent_fd, _):
            current = os.stat(target.name, dir_fd=parent_fd, follow_symlinks=False)
            if (current.st_dev, current.st_ino) != (root["dev"], root["ino"]):
                raise ValueError(f"{volume.name} の対象のinodeが変化しました: {path}")
            if root["kind"] == "dir":
                shutil.rmtree(target.name, dir_fd=parent_fd)
            else:
                os.unlink(target.name, dir_fd=parent_fd)


def stage1(d: Volume, e: Volume, apply: bool) -> None:
    for candidate in (ARCHIVE.parent, ARCHIVE, ARCHIVE / "raw", ARCHIVE / "processed"):
        if os.path.lexists(e.root / candidate):
            real_directory(e.root / candidate, e.mount)
    originals = {}
    for path, expected in RECORDINGS.items():
        dest = archive_destination(e, path)
        check_link(d, path, e.root / path)
        if os.path.lexists(dest) or sum(
            entry["kind"] == "file" for entry in target_entries(e, path).values()
        ) != expected:
            raise ValueError(
                f"保管先に既存物があるか移設元の件数が変化しました: {path}"
            )
        original = file_stat(e, path)
        originals[path] = original.st_dev, original.st_ino
        print(f"RENAME E: {path} -> {dest.relative_to(e.root)} [{expected} files]")
        print(f"UNLINK D: {path}")
    check_link(d, RETAINED, e.root / RETAINED)
    directories, links = retained_aliases(e)
    print(f"UNLINK D: {RETAINED}")
    print(f"UNLINK E: {RETAINED} [11 aliases, then rmdir]")
    old_d = {OUTCOME: 57}
    old_e = {BENCHMARKS / "README.md": 1}
    volume_plan(d, old_d)
    volume_plan(e, old_e)
    if not apply:
        return
    for path, identity in originals.items():
        dest = archive_destination(e, path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        real_directory(dest.parent, e.mount)
        rename(e.root / path, dest)
        moved = dest.lstat()
        if (moved.st_dev, moved.st_ino) != identity:
            raise ValueError(f"保管先のinodeが変化しました: {path}")
    for path in (*RECORDINGS, RETAINED):
        (d.root / old_path(path)).unlink()
    for alias in links:
        alias.unlink()
    for directory in reversed(directories):
        directory.rmdir()
    delete_files(d, old_d)
    delete_files(e, old_e)


def fixture_line(path: str, line: str) -> bool:
    # This path is recorded metadata in a fixed 2D test array.
    if path == "tests/unit/tasks/person_tracking/fixtures/meiji_cam1_frame76.json":
        return bool(
            re.fullmatch(
                r'"path": "[^"\n]*/data/tennis_multiview/processed/meiji_3cam/dataset/videos/'
                r'video_000/clips/clip_000/media/cam1\.mp4",',
                line,
            )
        )
    return line in FIXTURE_REFERENCES.get(path, ())


def reader_findings(checkout: Path) -> list[str]:
    # Read from the checkout whose committed code will be used after the cutover.
    searches = (
        (
            LEGACY_READERS,
            ["src", "scripts", "tests", ".agents/ops/storage_tier/config.toml"],
        ),
        (SFT_OLD_RECORDING_LOOKUP, ["src/tasks/event_vlm/sft"]),
        (WIDE_OLD_GT_OPTION, ["scripts/analysis/wide_domain_corpus.py"]),
    )
    locations = set()
    for pattern, paths in searches:
        result = subprocess.run(
            [
                "rg",
                "--json",
                "--hidden",
                "--no-ignore",
                "-g",
                "!**/__pycache__/**",
                "-g",
                "!**/node_modules/**",
                "-e",
                pattern,
                *paths,
            ],
            cwd=checkout,
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode not in (0, 1):
            raise ValueError(
                "rg の検査に失敗しました。src・scripts・tests を含むcheckoutで実行してください"
            )
        for item in map(json.loads, result.stdout.splitlines()):
            if item["type"] != "match":
                continue
            row = item["data"]
            path = row["path"]["text"]
            if not fixture_line(path, row["lines"]["text"].strip()):
                locations.add(f"{path}:{row['line_number']}")
    old_module = checkout / "src/tennis_scene/analytics/ingest/published_clip.py"
    if old_module.is_file():
        locations.add(str(old_module.relative_to(checkout)))
    return sorted(locations)


def require_reader_cutover(checkout: Path, merged_commit: str | None) -> None:
    if not merged_commit or not re.fullmatch(r"[0-9a-f]{40}", merged_commit):
        raise ValueError(
            "#3927 の統合コミットの完全SHAを --reader-cutover に指定してください"
        )
    if git_output(
        checkout,
        "status",
        "--porcelain",
        "--",
        "src",
        "scripts",
        "tests",
        ".agents/ops/storage_tier/config.toml",
    ):
        raise ValueError("旧参照の検査対象をコミット済みの状態にしてください")
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", merged_commit, "HEAD"],
        cwd=checkout,
        check=False,
    ).returncode:
        raise ValueError("#3927 の統合コミットを現在のcheckoutに取り込んでください")


def require_closed_tree(
    volume: Volume, files: set[Path], containers: tuple[Path, ...]
) -> None:
    allowed = files | set(containers)
    for parent in containers:
        target = volume.root / old_path(parent)
        real_directory(target, volume.mount)
        if any(
            child.relative_to(volume.root) not in allowed for child in target.iterdir()
        ):
            raise ValueError(
                f"{volume.name} の旧配置に一覧外の名前があります: {parent}"
            )


@contextmanager
def verified_mirror(d: Volume, e: Volume) -> Iterator[None]:
    from src.tennis_scene.match_layout import MatchLayout, match_lock
    from src.tennis_scene.match_manifest import verify_match_manifest

    local = MatchLayout(d.root / MATCH)
    mirror = MatchLayout(e.root / MATCH)
    real_directory(local.root, d.mount)
    real_directory(mirror.root, e.mount)
    with match_lock(local, exclusive=False), match_lock(mirror, exclusive=False):
        for volume, layout in ((d, local), (e, mirror)):
            try:
                verify_match_manifest(layout.root)
            except (OSError, ValueError) as error:
                raise ValueError(f"{volume.name} の試合を検証できません: {error}") from error
        if local.checksums.read_bytes() != mirror.checksums.read_bytes():
            raise ValueError("D/Eの試合のSHA256SUMSが異なります")
        yield


def stage2(
    checkout: Path, d: Volume, e: Volume, apply: bool, merged_commit: str | None
) -> None:
    found = reader_findings(checkout)
    if found:
        print("STAGE2 GATE: legacy reader references")
        for location in found:
            print(location)
        if apply:
            raise ValueError("旧配置を読む経路が残っています")
    else:
        print("STAGE2 GATE: rg found no legacy reader references")
    if apply:
        require_reader_cutover(checkout, merged_commit)
        if any(
            os.path.lexists(v.root / old_path(p))
            for v, paths in (
                (d, (*RECORDINGS, RETAINED, OUTCOME)),
                (e, (*RECORDINGS, RETAINED, BENCHMARKS / "README.md")),
            )
            for p in paths
        ):
            raise ValueError("第1段の操作を先に終えてください")
        require_closed_tree(d, set(STAGE2_D_FILES) | {BENCHMARKS}, STAGE2_D_EMPTY)
        require_closed_tree(e, set(STAGE2_E_FILES), STAGE2_E_EMPTY)

    check_link(d, BENCHMARKS, e.root / BENCHMARKS)
    print(f"UNLINK D: {BENCHMARKS}")
    volume_plan(d, STAGE2_D_FILES)
    volume_plan(e, STAGE2_E_FILES)
    readonly_containers: list[tuple[Volume, Path, tuple[int, int]]] = []
    for volume, empty in (d, STAGE2_D_EMPTY), (e, STAGE2_E_EMPTY):
        for path in empty:
            info = file_stat(volume, path)
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError(f"{volume.name} の空ディレクトリの予定パスが異なります: {path}")
            readonly = (info.st_mode & stat.S_IWUSR) == 0
            if readonly:
                readonly_containers.append((volume, path, (info.st_dev, info.st_ino)))
            print(
                f"RMDIR {volume.name}: {path} [dirs_without_owner_write={int(readonly)}]"
            )
    if apply:
        with verified_mirror(d, e):
            for volume, path, identity in readonly_containers:
                add_owner_write(volume, path, identity)
            (d.root / old_path(BENCHMARKS)).unlink()
            for volume, paths, empty in (
                (d, STAGE2_D_FILES, STAGE2_D_EMPTY),
                (e, STAGE2_E_FILES, STAGE2_E_EMPTY),
            ):
                delete_files(volume, paths)
                for path in empty:
                    (volume.root / old_path(path)).rmdir()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("stage1", "stage2", "check-readers"))
    parser.add_argument("--mirror-mount", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--reader-cutover")
    args = parser.parse_args()
    checkout = Path(git_output(Path.cwd(), "rev-parse", "--show-toplevel"))
    if args.phase == "check-readers":
        if args.apply:
            parser.error("check-readers は読み取り専用です")
        found = reader_findings(checkout)
        if found:
            print("\n".join(found))
        return int(bool(found))
    if args.mirror_mount is None:
        parser.error("データの検査には --mirror-mount が必要です")
    try:
        d, e = volumes(checkout, args.mirror_mount)
        if args.phase == "stage1":
            stage1(d, e, args.apply)
        else:
            stage2(checkout, d, e, args.apply, args.reader_cutover)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
