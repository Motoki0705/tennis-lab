from __future__ import annotations

from pathlib import Path

import pytest

from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.identity.pairs import (
    TeamAnchor,
    identity_spans,
    pair_key,
    resolve_teams,
    stable_court_spans,
)
from tests.support.tennis_scene.analytics_identity import make_identity_fixture
from tests.support.tennis_scene.analytics_ingest import digest, make_ingest_fixture


@pytest.mark.parametrize(
    ("broken", "message"),
    [
        ("manifest", "SHA-256 mismatch"),
        ("links", "SHA"),
        ("order", "must match the P axis"),
    ],
)
def test_identity_benchmark_rejects_bad_pins_and_sidecar_order(
    tmp_path: Path,
    broken: str,
    message: str,
) -> None:
    root = make_identity_fixture(
        make_ingest_fixture(tmp_path), bad_order=broken == "order"
    )
    pin = digest(root / "manifest.json")
    if broken == "manifest":
        pin = "0" * 64
    if broken == "links":
        links = root / "player_identity_links.json"
        links.write_bytes(links.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=message):
        IdentityBenchmark.load(root, pin)


def test_mixed_spans_keep_unassigned_frames_and_original_interval_numbers(
    tmp_path: Path,
) -> None:
    root = make_identity_fixture(make_ingest_fixture(tmp_path))
    benchmark = IdentityBenchmark.load(root, digest(root / "manifest.json"))
    clip = benchmark.clips["video_000/clip_009"]
    scene, events = clip.read_scene(benchmark.sidecars)
    spans = identity_spans(scene)
    assert [
        (
            i.track_id,
            i.start,
            i.end,
            i.global_id,
            i.evidence["sidecar_frame_interval_index"],
        )
        for i in spans
        if i.local_index == 0
    ] == [
        (15, 0, 15, "p1", 1),
        (15, 15, 18, None, None),
        (15, 18, 36, "p4", 0),
    ]
    assert {event[0] for event in events} >= {"e001", "e004", "e006"}
    court = stable_court_spans(scene, spans)
    assert [(s.start, s.end, s.reason) for s in court] == [
        (0, 15, None),
        (15, 18, "global_identity_unresolved"),
        (18, 36, "duplicate_global_identity"),
    ]
    assert court[0].members(spans) == (("p1", "p3"), ("p2", "p4"))


def test_court_switch_keeps_pair_key_and_conflicting_scoring_anchors_abstain(
    tmp_path: Path,
) -> None:
    root = make_identity_fixture(make_ingest_fixture(tmp_path))
    benchmark = IdentityBenchmark.load(root, digest(root / "manifest.json"))
    teams = []
    for name in ("clip_012", "clip_030"):
        scene, _ = benchmark.clips[f"video_000/{name}"].read_scene(benchmark.sidecars)
        spans = identity_spans(scene)
        (court,) = stable_court_spans(scene, spans)
        teams.append(court.members(spans))
    assert teams[0] == teams[1][::-1]
    a, b = teams[1]
    assert pair_key(a) == '["p1","p3"]'
    first = TeamAnchor(a, b, "A", {"clip": "clip_012"})
    agreed = resolve_teams(
        {(a, b)}, (first, TeamAnchor(b, a, "B", {"clip": "clip_030"}))
    )
    assert agreed.teams == {a: "A", b: "B"}
    conflict = resolve_teams(
        {(a, b)}, (first, TeamAnchor(b, a, "A", {"clip": "clip_030"}))
    )
    assert conflict.teams == {}
    assert conflict.reason == "conflicting_scoring_anchors"
    assert {row["clip"] for row in conflict.evidence_for(a)["anchors"]} == {
        "clip_012",
        "clip_030",
    }


def test_singles_one_player_per_side_and_short_observations_are_held(
    tmp_path: Path,
) -> None:
    root = make_identity_fixture(make_ingest_fixture(tmp_path))
    benchmark = IdentityBenchmark.load(root, digest(root / "manifest.json"))
    scene, _ = benchmark.clips["video_000/clip_012"].read_scene(benchmark.sidecars)
    scene.metadata["players_per_side"] = 1
    assert scene.player_valid is not None
    scene.player_valid[2:] = False
    scene.player_valid[1, 1:12] = False
    identities = identity_spans(scene)
    short, incomplete, stable = stable_court_spans(scene, identities)
    assert (short.start, short.end, short.reason) == (0, 1, "court_roster_not_stable")
    assert (incomplete.start, incomplete.end, incomplete.reason) == (
        1,
        12,
        "court_roster_incomplete",
    )
    assert (stable.start, stable.end, stable.members(identities)) == (
        12,
        36,
        (("p2",), ("p1",)),
    )
    assert pair_key(stable.members(identities)[1]) == "p1"
