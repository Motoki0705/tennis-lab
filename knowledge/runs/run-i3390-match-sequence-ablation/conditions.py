"""Pinned observation conditions for the Meiji ablation."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from typing import Literal

from src.tennis_scene.analytics.ingest.v4_reader import SERVE_SUBTYPES, V4Clip, V4Event
from src.tennis_scene.analytics.player_observations.candidates import build_observations
from src.tennis_scene.analytics.player_observations.inputs import (
    FrozenInputs,
    IdentityCondition,
)
from src.tennis_scene.analytics.point_outcome.sequence.connections import (
    RelaxedConstraint,
)
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    V6_MANIFEST,
    V6_SUMS,
    MeijiObservations,
    read_meiji_observations,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    annotation_events,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    PlayerEvidence,
    load_player_evidence,
)
from src.utils.inference_benchmark_inputs import read_pinned_json

C18 = import_module("knowledge.runs.run-i3353-match-sequence.compare")
BINDING = "d61bd7538591d4904108aec00341568b654673d3206b2bd2b1d7091d934f72bd"


@dataclass(frozen=True)
class Condition:
    players: Literal["none", "roots", "wrists"]
    identity: IdentityCondition | None = None
    relaxed_constraint: RelaxedConstraint | None = None
    coarse_events: bool = False


CONTROL = Condition("wrists", "match_default")
CONDITIONS = {
    "ball": Condition("none"),
    "roots-auto": Condition("roots", "match_default"),
    "wrists-auto": CONTROL,
    "roots-gt": Condition("roots", "gt_id"),
    "wrists-gt": Condition("wrists", "gt_id"),
    "without-service-order": replace(CONTROL, relaxed_constraint="service_order"),
    "without-end-changes": replace(CONTROL, relaxed_constraint="end_changes"),
    "without-game-boundary": replace(CONTROL, relaxed_constraint="game_boundary"),
    "coarse-events": replace(CONTROL, coarse_events=True),
}


def coarse_event(event: V4Event) -> V4Event:
    kind, subtype = event.kind, None
    if event.subtype in SERVE_SUBTYPES:
        # The annotated estimator uses membership in SERVE_SUBTYPES as a
        # serve marker. Give both serve styles the same internal representation.
        subtype = SERVE_SUBTYPES[0]
    elif kind in ("net", "unknown"):
        kind = "unknown"
    elif kind != "shot" and kind != "bounce":
        raise ValueError(f"Unexpected adopted contact kind: {kind!r}")
    return replace(
        event,
        kind=kind,
        subtype=subtype,
        in_point=True,
        evidence={},
        court_side=event.court_side if kind == "shot" else None,
        excluded_reason=None,
        outside_point_reason=None,
    )


def coarse_clip(clip: V4Clip) -> V4Clip:
    return replace(
        clip,
        events=tuple(
            coarse_event(event) for event in clip.events if event.adopted_in_v4
        ),
    )


def player_filename(condition: Condition) -> str:
    return f"{condition.players}-{condition.identity}{'-coarse' if condition.coarse_events else ''}.json"


def prepare_players(dataset: Path, output: Path) -> dict[str, str]:
    root = (dataset / "benchmarks" / "multiview-v6").resolve(strict=True)
    frozen = FrozenInputs(
        root,
        read_pinned_json(root / "manifest.json", V6_MANIFEST),
        read_meiji_observations(
            dataset, boundaries="observed", opening="unknown", identity=None
        ).release,
    )
    coarse = replace(
        frozen,
        release=replace(
            frozen.release,
            clips=tuple(coarse_clip(clip) for clip in frozen.release.clips),
        ),
    )
    result = {}
    for identity in ("match_default", "gt_id"):
        ids = frozen.identity(
            identity,
            auto_binding_sha256=BINDING if identity == "match_default" else None,
        )
        conditions = [Condition("roots", identity), Condition("wrists", identity)]
        if identity == "match_default":
            conditions.append(CONDITIONS["coarse-events"])
        for condition in conditions:
            candidates = build_observations(
                coarse if condition.coarse_events else frozen,
                ids,
                opening_a_end=1,
                roster_only=condition.players == "roots",
            )
            data = (
                json.dumps(
                    candidates, sort_keys=True, ensure_ascii=False, allow_nan=False
                )
                + "\n"
            ).encode()
            digest = sha256(data).hexdigest()
            if (
                condition.players == "wrists"
                and not condition.coarse_events
                and digest != C18.PINS[identity]
            ):
                raise ValueError(
                    f"{identity}: frozen C16 candidate bytes differ ({digest})"
                )
            filename = player_filename(condition)
            with (output / filename).open("xb") as stream:
                stream.write(data)
            result[filename] = digest
    return result


def load_condition(
    dataset: Path,
    condition: Condition,
    player_root: Path,
    player_pins: dict[str, str],
) -> tuple[MeijiObservations, PlayerEvidence]:
    observed = read_meiji_observations(
        dataset,
        boundaries="observed",
        opening="unknown",
        identity=condition.identity,
    )
    if condition.identity is None:
        return observed, PlayerEvidence({}, {}, {})
    if condition.coarse_events:
        events = {
            clip.clip_id: annotation_events(coarse_clip(clip).events)
            for clip in observed.release.clips
        }
        observed = replace(
            observed,
            match=replace(
                observed.match,
                clips=tuple(
                    replace(clip, events=events[clip.clip_id])
                    for clip in observed.match.clips
                ),
            ),
        )
    filename = player_filename(condition)
    digest = player_pins[filename]
    evidence = load_player_evidence(
        player_root / filename,
        digest,
        observed.match,
        dataset=observed.release.dataset_id,
        video=observed.release.video_id,
        manifest=V6_MANIFEST,
        sums=V6_SUMS,
        condition=condition.identity,
    )
    return replace(observed, pins={**observed.pins, "c16": digest}), evidence
