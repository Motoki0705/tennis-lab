from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.identity.pairs import (
    IdentitySpan,
    TeamAnchor,
    auto_link_spans,
    identity_spans,
    pair_key,
    resolve_teams,
    stable_court_spans,
    stable_roster_spans,
)
from src.tennis_scene.player_identity_schema import (
    PlayerIdentityInterval,
    PlayerIdentityRow,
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
        links = next((root / "scene/player_identity").glob("*/player_identity_links.json"))
        links.write_bytes(links.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=message):
        IdentityBenchmark.load(root, pin)


def test_mixed_spans_keep_unassigned_frames_and_original_interval_numbers(
    tmp_path: Path,
) -> None:
    root = make_identity_fixture(make_ingest_fixture(tmp_path))
    benchmark = IdentityBenchmark.load(root, digest(root / "manifest.json"))
    clip = benchmark.clips["match_001/clip_009"]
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


def test_auto_link_spans_preserve_full_tracks_and_reject_other_inputs(
    tmp_path: Path,
) -> None:
    root = make_identity_fixture(make_ingest_fixture(tmp_path, duplicate="shared_serve"))
    benchmark = IdentityBenchmark.load(root, digest(root / "manifest.json"))
    clip_id = "match_001/clip_010"
    sidecars = benchmark.sidecars
    scene, _ = benchmark.clips[clip_id].read_scene(sidecars)
    spans = auto_link_spans(clip_id, scene, sidecars)
    assert [(span.track_id, span.global_id) for span in spans] == [
        (15, None),
        (6, "p2"),
        (24, "p3"),
        (37, "p4"),
    ]
    assert spans[0] == IdentitySpan(
        0, 15, 0, scene.num_frames, None,
        {
            "local_player_index": 0,
            "sidecar_row": {"clip_id": clip_id, "local_player_index": 0},
            "identity_status": "unresolved",
            "purity": "unknown",
            "reason": "fixture identity",
        },
    )

    assert scene.player_track_ids is not None
    error = "auto_link identities differ from the observed P axis"
    reversed_tracks = replace(scene, player_track_ids=scene.player_track_ids[::-1])
    annotation_sidecars = replace(sidecars, links={**sidecars.links, "source": "annotation"})
    with pytest.raises(ValueError, match=error):
        auto_link_spans(clip_id, reversed_tracks, sidecars)
    with pytest.raises(ValueError, match=error):
        auto_link_spans(clip_id, replace(scene, player_track_ids=None), sidecars)
    with pytest.raises(ValueError, match=error):
        auto_link_spans(clip_id, scene, annotation_sidecars)

    rows = sidecars.per_clip[clip_id]
    interval: PlayerIdentityInterval = {"start_frame": 0, "end_frame": 2, "global_player_id": "p2"}
    invalid_rows: tuple[PlayerIdentityRow, ...] = (
        {**rows[1], "status": "new_identity"},
        {**rows[1], "frame_intervals": [interval]},
    )
    for incompatible in invalid_rows:
        changed = {**sidecars.per_clip, clip_id: [rows[0], incompatible, *rows[2:]]}
        with pytest.raises(ValueError, match=error):
            auto_link_spans(clip_id, scene, replace(sidecars, per_clip=changed))


def test_court_switch_keeps_pair_key_and_conflicting_scoring_anchors_abstain(
    tmp_path: Path,
) -> None:
    root = make_identity_fixture(make_ingest_fixture(tmp_path))
    benchmark = IdentityBenchmark.load(root, digest(root / "manifest.json"))
    teams = []
    for name in ("clip_012", "clip_030"):
        scene, _ = benchmark.clips[f"match_001/{name}"].read_scene(benchmark.sidecars)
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
    scene, _ = benchmark.clips["match_001/clip_012"].read_scene(benchmark.sidecars)
    scene.metadata["players_per_side"] = 1
    assert scene.player_valid is not None
    scene.player_valid[2:] = False
    scene.player_valid[1, 1:12] = False
    identities = identity_spans(scene)
    short, incomplete, stable = stable_court_spans(scene, identities, bridge_short_gaps=True)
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


def _doubles_roots(
    frames: int,
) -> tuple[NDArray[np.float32], NDArray[np.bool_], list[IdentitySpan]]:
    positions: NDArray[np.float32] = np.zeros((4, frames, 3), dtype=np.float32)
    positions[:, :, 1] = np.array([-7, 3, -5, 9], dtype=np.float32)[:, None]
    valid: NDArray[np.bool_] = np.ones((4, frames), dtype=np.bool_)
    spans = [
        IdentitySpan(i, track_id, 0, frames, f"p{i + 1}", {})
        for i, track_id in enumerate((12, 8, 35, 23))
    ]
    return positions, valid, spans


def test_doubles_bridges_multiple_bounded_gaps_with_half_open_evidence() -> None:
    roots, valid, identities = _doubles_roots(36)
    valid[0, 10:12] = False
    roots[1, 13:15, 1] = 0.1  # Inside the net deadband, with a valid root.
    valid[2, 25] = False

    [span] = stable_roster_spans(roots, valid, identities, fps=40, size=2, bridge_short_gaps=True)
    assert (span.start, span.end, span.reason) == (0, 36, None)
    assert span.members(identities) == (("p1", "p3"), ("p2", "p4"))
    assert span.bridged_gaps == ((10, 15), (25, 26))
    observed_only = stable_roster_spans(roots, valid, identities, fps=40, size=2)
    assert [(span.start, span.end) for span in observed_only if span.reason is None] == [
        (0, 10), (15, 25), (26, 36),
    ]


@pytest.mark.parametrize(
    ("gap_frames", "net_distance", "bridged"),
    [
        pytest.param(10, 3, True, id="quarter-second"),
        pytest.param(11, 3, False, id="beyond-cap"),
        pytest.param(4, 0.75, False, id="net-round-trip-at-limit"),
        pytest.param(4, 0.875, True, id="net-round-trip-too-far"),
    ],
)
def test_doubles_bridge_checks_time_cap_and_net_round_trip(
    gap_frames: int, net_distance: float, bridged: bool,
) -> None:
    stop = 10 + gap_frames
    roots, valid, identities = _doubles_roots(stop + 10)
    roots[0, :, 1] = -net_distance
    valid[0, 10:stop] = False
    spans = stable_roster_spans(roots, valid, identities, fps=40, size=2, bridge_short_gaps=True)
    if bridged:
        [span] = spans
        assert span.bridged_gaps == ((10, stop),)
    else:
        assert [(span.start, span.end, span.reason) for span in spans] == [
            (0, 10, None), (10, stop, "court_roster_incomplete"), (stop, stop + 10, None),
        ]


@pytest.mark.parametrize("change", ["end_change", "pair_change", "opposite_observation"])
def test_doubles_does_not_bridge_conflicting_rosters(change: str) -> None:
    roots, valid, identities = _doubles_roots(22)
    valid[2, 10:12] = False
    if change == "end_change":
        roots[:, 12:, 1] *= -1
    elif change == "pair_change":
        roots[:2, 12:, 1] *= -1
    else:
        roots[0, 10, 1] = 1
    before, hold, after = stable_roster_spans(
        roots, valid, identities, fps=40, size=2, bridge_short_gaps=True,
    )
    assert (before.end, hold.start, hold.end, after.start) == (10, 10, 12, 12)
    assert hold.reason == "court_roster_incomplete"


def test_doubles_does_not_bridge_an_unresolved_identity_interval() -> None:
    roots, valid, identities = _doubles_roots(21)
    player = identities.pop(0)
    identities.extend([
        replace(player, end=10),
        replace(player, start=10, end=11, global_id=None),
        replace(player, start=11),
    ])
    before, hold, after = stable_roster_spans(
        roots, valid, identities, fps=40, size=2, bridge_short_gaps=True,
    )
    assert before.members(identities) == after.members(identities)
    assert (hold.start, hold.end, hold.reason) == (10, 11, "global_identity_unresolved")


def test_doubles_applies_time_cap_across_a_short_reappearance() -> None:
    roots, valid, identities = _doubles_roots(31)
    valid[0, 10:15] = valid[0, 16:21] = False
    spans = stable_roster_spans(roots, valid, identities, fps=40, size=2, bridge_short_gaps=True)
    assert [(span.start, span.end, span.reason) for span in spans] == [
        (0, 10, None), (10, 15, "court_roster_incomplete"), (15, 16, "court_roster_not_stable"),
        (16, 21, "court_roster_incomplete"), (21, 31, None),
    ]


def test_doubles_keeps_short_clip_edge_gaps_on_hold() -> None:
    roots, valid, identities = _doubles_roots(14)
    valid[0, :2] = valid[3, 12:] = False
    spans = stable_roster_spans(roots, valid, identities, fps=40, size=2, bridge_short_gaps=True)
    assert [(span.start, span.end, span.reason) for span in spans] == [
        (0, 2, "court_roster_incomplete"), (2, 12, None), (12, 14, "court_roster_incomplete"),
    ]
