"""Which views the short trial takes, and what it keeps from Drive."""

from pathlib import Path

import pytest

from src.tasks.mono_scene_fm.selfcorrect import scope
from src.tasks.mono_scene_fm.selfcorrect.config import NAME, SMOKE
from src.tasks.mono_scene_fm.selfcorrect.objective import RECOMPUTE_FROM
from src.tasks.mono_scene_fm.selfcorrect.scope import (
    RecordsOnly,
    compared,
    ends_of,
    few,
    largest,
    scope_of,
)
from src.utils.artifact_store import RcloneArtifactStore


def row(clip: int, frames: int, side: int = 2, camera: int = 0) -> dict:
    return dict(
        clip=f"clip_{clip:03}",
        frames=frames,
        players_per_side=side,
        file=f"clip_{clip:03}-cam{camera}.npz",
    )


def test_the_largest_views_count_the_players_and_the_way_the_backward_pass_runs():
    below = RECOMPUTE_FROM - 1
    sizes = [(1140, 4), (1178, 2), (below, 2), (below, 4), (RECOMPUTE_FROM, 2), (9, 4)]
    assert largest(sizes) == [0, 1, 3]
    # One view may be the largest in two ways, and is tried once.
    assert largest([(below, 4), (below, 2)]) == [0, 1]
    with pytest.raises(ValueError, match="No view to try: singles"):
        largest([(5, 4)])


def test_the_few_views_hold_every_extreme_and_no_clip_twice():
    rows = [row(i, 100 + 10 * i, 1 + i % 2, c) for i in range(40) for c in range(2)]
    rows += [row(50, 1178, 1), row(51, 1140), row(52, 799), row(53, 40)]
    found = few(rows, 10)
    clips = [r["clip"] for r in found]
    assert len(set(clips)) == len(clips) == 10
    assert {"clip_050", "clip_051", "clip_052", "clip_053"} < set(clips)
    assert {r["players_per_side"] for r in found} == {1, 2}
    assert found == [r for r in rows if r in found]  # in the order of all views
    assert few(rows, 10) == found
    with pytest.raises(ValueError, match="Expected 10 clips"):
        few(rows[-9:], 10)


def test_the_ends_are_two_views_or_the_only_one():
    rows = [row(0, 7), row(1, 3), row(2, 9)]
    assert [r["frames"] for r in ends_of(rows)] == [3, 9]
    assert ends_of(rows[:1]) == rows[:1]


def test_the_compared_views_are_the_shortest_a_usual_one_and_the_longest():
    rows = [row(0, 1140), row(1, 1178, 1), row(2, 290), row(3, 88, 1), row(4, 330)]
    rows += [row(5, 1000), row(6, 900, 1)]
    assert [r["frames"] for r in compared(rows, longest=False)] == [88, 290]
    assert [r["frames"] for r in compared(rows, longest=True)] == [88, 290, 1140, 1178]
    # One view may be two of them, and is compared once.
    assert compared(rows[:2], longest=True) == rows[:2]
    assert scope_of(SMOKE).compare_longest and not scope_of(NAME).compare_longest


def test_the_trial_differs_from_the_run_in_these_values_alone():
    run, trial = scope_of(NAME), scope_of(SMOKE)
    a, b = (s.cfg.model_dump() for s in (run, trial))
    assert {k for k in a if a[k] != b[k]} == {
        "name",
        "draws_of",
        "updates",
        "warmup_updates",
        "checkpoint_every",
        "validate_every",
    }
    assert run.cfg.total == 50_000 and run.archive is RcloneArtifactStore
    assert run.samplers[0] == trial.samplers[0]
    with pytest.raises(
        ValueError, match="Expected e035-selfcorrect, e036-a, .*, e036-e, e035-smoke"
    ):
        scope_of("e034-allmatch-video")


def test_the_trial_sends_its_records_and_no_weights(tmp_path, monkeypatch):
    sent: list[Path] = []
    monkeypatch.setattr(
        RcloneArtifactStore, "publish_file", lambda self, path: sent.append(path)
    )
    config = tmp_path / "rclone.conf"
    config.touch(0o600)
    store = RecordsOnly(
        tmp_path, remote="no-such-remote", remote_root="test", config_path=config
    )
    for name in ("last.ckpt", "resume-0.ckpt", "checkpoint.json", "metrics.jsonl"):
        store.publish_file(tmp_path / name)
    assert [p.name for p in sent] == ["checkpoint.json", "metrics.jsonl"]
    assert scope.scope_of(SMOKE).archive is RecordsOnly
