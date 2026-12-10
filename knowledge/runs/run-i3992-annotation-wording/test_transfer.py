"""Exercise the migration controls against a disposable reconstructed match."""

from __future__ import annotations

import json

import pytest
from prune_stage import inventory_with_sums, orphaned_generations, retirement_plan
from transfer import apply, dry_run, inventory_delta, restore

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import generate_match_manifest, read_match_inventory
from tests.unit.tennis_scene.conftest import v2_scene as v2_scene
from tests.unit.tennis_scene.test_match_manifest import reconstructed_match as reconstructed_match


def test_apply_and_restore_replacement_addition_and_retirement(reconstructed_match: MatchLayout) -> None:
    live = reconstructed_match
    clip_dir = live.clip_scene_dir("clip_012")
    marked = json.loads((clip_dir / "annotation.json").read_bytes())
    archive = clip_dir / marked["scene_result"]
    text_name = "annotation-text.json"
    retired_name = live.relative(clip_dir / "exports" / "retired" / "scene.npz")
    added_name = live.relative(clip_dir / "exports" / "added" / "scene.npz")
    text = live.root / text_name
    retired = live.root / retired_name
    text.write_bytes(b'{"text":"before"}\n')
    retired.parent.mkdir()
    retired.hardlink_to(archive)
    generate_match_manifest(live.root)
    before = read_match_inventory(live.root)

    staged = MatchLayout(live.root.parent / "candidate" / live.match_id)
    for name in before.checksums.keys() - {text_name, retired_name, "manifest.json"}:
        path = staged.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.hardlink_to(live.root / name)
    (staged.root / text_name).write_bytes(b'{"text":"after"}\n')
    added = staged.root / added_name
    added.parent.mkdir()
    added.hardlink_to(retired)
    lock = staged.clip_scene_dir("clip_012") / ".scene.lock"
    lock.touch()
    generate_match_manifest(staged.root)
    after = read_match_inventory(staged.root)
    receipt = {
        "baseline": {"manifest_sha256": before.manifest_sha256, "checksums_sha256": before.checksums_sha256},
        "candidate": {"manifest_sha256": after.manifest_sha256, "checksums_sha256": after.checksums_sha256},
        "files": inventory_delta(inventory_with_sums(before), inventory_with_sums(after)),
    }
    result = dry_run(live, staged, receipt)
    assert result["paths"]["remove"] == {retired_name: [retired.stat().st_size, None]}
    assert result["paths"]["add"] == {added_name: [None, added.stat().st_size]}
    assert result["paths"]["replace"][text_name] == [18, 17]
    assert result["runtime_locks_in_plan"] == 0
    assert result["bytes_by_action"]["remove"]["before"] == retired.stat().st_size
    assert text.read_bytes() == b'{"text":"before"}\n'

    backup = live.root.parent / "backup"
    apply(live, staged, backup, receipt)
    assert not retired.parent.exists()
    assert text.read_bytes() == b'{"text":"after"}\n'
    assert (backup / live.match_id / retired_name).samefile(live.root / added_name)
    assert (backup / live.match_id / text_name).read_bytes() == b'{"text":"before"}\n'
    assert inventory_with_sums(read_match_inventory(live.root)) == inventory_with_sums(after)

    restore(live, backup, receipt)
    assert not (live.root / added_name).parent.exists()
    assert text.read_bytes() == b'{"text":"before"}\n'
    assert retired.samefile(archive)
    assert inventory_with_sums(read_match_inventory(live.root)) == inventory_with_sums(before)


def test_preexisting_orphan_is_reported_and_preserved(reconstructed_match: MatchLayout) -> None:
    layout = reconstructed_match
    orphan = layout.clip_scene_dir("clip_012") / "configs" / "orphan.yaml"
    raw = b"device: cpu\n"
    orphan.write_bytes(raw)
    generate_match_manifest(layout.root)
    inventory = read_match_inventory(layout.root)

    assert orphaned_generations(inventory) == {layout.relative(orphan)}
    with pytest.raises(ValueError, match="Source generations already lack an active reference.*orphan.yaml"):
        retirement_plan(inventory, inventory)
    assert orphan.read_bytes() == raw
