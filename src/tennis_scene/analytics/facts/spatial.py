"""Project the spatial observations needed by video questions."""

from __future__ import annotations

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import (
    Candidate,
    FactKind,
    FactRecord,
    FactSource,
    SourceKind,
)
from src.tennis_scene.analytics.positioning_contract import POSITION_TABLE

_GEOMETRY_SOURCES = {
    "observed": SourceKind.GEOMETRY_OBSERVED,
    "estimated": SourceKind.GEOMETRY_ESTIMATED,
}


def project_contact_side(
    projection: Projection, contact: FactRecord, event: Record
) -> None:
    side = event.get("court_side")
    projection.add(
        FactKind.CONTACT_COURT_SIDE,
        contact.subject,
        FactSource("ball_events", event["id"], contact.source.kind, "court_side"),
        value=side if side in (-1, 1) else None,
        reason="contact_court_side_unresolved",
        excluded=contact.exclusion_reason,
        dependencies=(contact,),
    )


def project_bounce(
    projection: Projection, shot: Record, contact: FactRecord, landing: FactRecord
) -> None:
    source_kind = _GEOMETRY_SOURCES.get(
        shot["landing_source_kind"], SourceKind.GEOMETRY
    )
    source = FactSource(
        "shot_geometry_features", shot["id"], source_kind, "first_bounce_time_s"
    )
    frame = shot["first_bounce_frame"]
    time_s = shot.get("first_bounce_time_s")
    value = (
        {"frame": frame, "time_s": time_s}
        if frame is not None and time_s is not None
        else None
    )
    candidate = Candidate(value, source) if value is not None else None
    projection.add(
        FactKind.FIRST_BOUNCE,
        contact.subject,
        source,
        value=value if source_kind == SourceKind.GEOMETRY_OBSERVED else None,
        prediction=candidate,
        candidates=(candidate,) if candidate else (),
        reason=shot["landing_missing_reason"]
        or (
            "landing_estimated"
            if source_kind == SourceKind.GEOMETRY_ESTIMATED
            else "first_bounce_unobserved"
        ),
        excluded=landing.exclusion_reason,
        dependencies=(contact,),
    )


def project_crossing_times(
    projection: Projection, contacts: dict[int, FactRecord]
) -> None:
    for row in projection.tables.get("net_plane_crossings", ()):
        contact = contacts.get(row["ball_event_id"])
        if contact is None or not row["is_primary"]:
            continue
        observed = row["source_kind"] == "observed"
        source = FactSource(
            "net_plane_crossings",
            row["id"],
            _GEOMETRY_SOURCES[row["source_kind"]],
            "time_s",
        )
        candidate = Candidate(row["time_s"], source)
        projection.add(
            FactKind.NET_CROSSING_TIME,
            contact.subject,
            source,
            value=candidate.value if observed else None,
            prediction=candidate,
            candidates=(candidate,),
            reason="net_crossing_estimated",
            excluded=contact.exclusion_reason,
            dependencies=(contact,),
        )


def project_position_zones(
    projection: Projection, contacts: dict[int, FactRecord]
) -> None:
    for row in projection.tables.get(POSITION_TABLE, ()):
        contact = contacts.get(row["event_id"])
        if contact is None or row["phase"] not in ("shot_contact", "serve_contact"):
            continue
        projection.add(
            FactKind.PLAYER_POSITION_ZONE,
            contact.subject,
            FactSource(POSITION_TABLE, row["id"], SourceKind.GEOMETRY_OBSERVED, "zone"),
            value=row["zone"],
            reason=row["zone_missing_reason"] or "player_zone_unobserved",
            excluded=contact.exclusion_reason,
            dependencies=(contact,),
            metadata={
                field: row[field]
                for field in ("frame", "phase", "slot", "input_sha256")
            },
        )
