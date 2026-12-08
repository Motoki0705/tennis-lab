"""Check the recorded pre-cutover hardlinks and the pinned pose bundle."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from cutover import BENCHMARKS, STAGE2_E_FILES, git_output, volume_plan, volumes
from storage_tier.filesystem import real_directory

POSE_MANIFEST = "3dc496513380a39d4511ff7f8711f4192eababa5109f6a0506f88a60baa70580"
ALIAS_LOCATIONS = (
    Path(".worktree-outputs/parent-1722-issue-2605-primary"),
    Path(".worktree-outputs/parent-2742-issue-2742-solver"),
    Path(".worktree-outputs/parent-2748-issue-2939-primary"),
    Path(".worktree-outputs/parent-2882-issue-3113-primary"),
)
MOUNT_RELATIVE_ALIAS = Path("tennis-lab-demo.xcx2PbVb")


def alias_inodes(
    root: Path, expected: Counter[tuple[int, int]], device: int
) -> Iterator[tuple[int, int]]:
    # Directory entry inodes avoid stat calls on unrelated files.
    pending = [root]
    while pending:
        directory = pending.pop()
        state = directory.lstat()
        if state.st_dev != device or directory.is_symlink():
            continue
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
                elif (device, entry.inode()) in expected and entry.is_file(
                    follow_symlinks=False
                ):
                    info = entry.stat(follow_symlinks=False)
                    yield info.st_dev, info.st_ino


def audit_aliases(checkout: Path, mount: Path) -> None:
    _, mirror = volumes(checkout, mount)
    target_names, inodes = volume_plan(mirror, STAGE2_E_FILES, announce=False)
    expected = Counter(
        {
            key: nlink - target_names[key]
            for key, (nlink, _) in inodes.items()
            if nlink > target_names[key]
        }
    )
    found: Counter[tuple[int, int]] = Counter()
    locations = [(str(rel), mirror.root / rel) for rel in ALIAS_LOCATIONS] + [
        (
            f"[mount-relative]/{MOUNT_RELATIVE_ALIAS}",
            mirror.mount / MOUNT_RELATIVE_ALIAS,
        )
    ]
    for label, path in locations:
        real_directory(path, mirror.mount)
        hits = Counter(alias_inodes(path, expected, mirror.root.stat().st_dev))
        found.update(hits)
        allocated = sum(inodes[key][1] for key in hits)
        print(
            f"ALIAS E: {label} names={hits.total()} inodes={len(hits)} allocated_bytes={allocated}"
        )
    if found != expected:
        raise ValueError(
            "別名の集計が現在のリンク数と一致しません: "
            f"names={found.total()}, expected={expected.total()}"
        )
    print(f"ALIAS E TOTAL: names={found.total()} inodes={len(found)}")


def audit_pose(checkout: Path, mount: Path) -> None:
    from src.tennis_scene.evaluation.player_pose.bundle import (
        load_body_input_manifest,
        load_manifest,
        load_reference_frames,
    )

    _, mirror = volumes(checkout, mount)
    root = mirror.root / BENCHMARKS / "multiview-player-evaluation-v1"
    manifest = load_manifest(root, expected_sha256=POSE_MANIFEST)
    body = load_body_input_manifest(root, expected_sha256=POSE_MANIFEST)
    frames = load_reference_frames(root, expected_sha256=POSE_MANIFEST)
    if len(frames) != manifest["evaluation_images"]:
        raise ValueError("人物poseの評価画像数が目録と異なります")
    for clip in manifest["clips"]:
        print(
            f"POSE: {clip['clip_id']} source_frames={clip['source_frames']} "
            f"evaluation_frames={len(clip['evaluation_frames'])} overlays={len(clip['overlays'])}"
        )
    print(
        f"POSE TOTAL: source_frames={manifest['source_frames']} "
        f"evaluation_frames={manifest['evaluation_frames']} evaluation_images={len(frames)} "
        f"body_inputs={len(body['clips'])} manifest_sha256={POSE_MANIFEST}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", choices=("aliases", "pose"))
    parser.add_argument("--mirror-mount", required=True, type=Path)
    args = parser.parse_args()
    checkout = Path(git_output(Path.cwd(), "rev-parse", "--show-toplevel"))
    function = audit_aliases if args.audit == "aliases" else audit_pose
    try:
        function(checkout, args.mirror_mount)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
