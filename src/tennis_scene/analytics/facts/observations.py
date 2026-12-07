"""Project contact, attribution and geometry observations."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import (
    Candidate,
    Decision,
    FactKind,
    FactRecord,
    FactSource,
    SourceKind,
)
from src.tennis_scene.analytics.geometry import representative_landing_bins
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.tennis_scene.analytics.shot_analysis import (
    ContactZoneEvidence,
    nearest_contact_zone,
)

LINE_RESULTS = frozenset(("in", "out_long", "out_wide", "out_both"))
LANDING_OUTSIDE = frozenset(
    (
        "bounce_outside_point",
        "intercepted_before_bounce",
        "let_after_bounce",
        "net_stopped",
        "self_court_bounce",
        "service_let",
    )
)


def project_contacts(projection: Projection) -> dict[int, FactRecord]:
    contacts = {}
    for event in projection.events.values():
        table = "ball_events"
        row_id = event["id"]
        subject = projection.event_subject(row_id)
        kind = SourceKind(event["event_source"])
        metadata = {
            name: event.get(name)
            for name in (
                "status",
                "adopted_in_v4",
                "in_point",
                "statistical_eligible",
                "excluded_reason",
            )
        }
        excluded = (
            "v4_not_adopted"
            if event["adopted_in_v4"] is False
            else "outside_point"
            if not event["in_point"]
            else None
        )
        reason = (
            "contact_not_statistically_eligible"
            if event["statistical_eligible"] is False
            else f"contact_{event['status'] or 'status_missing'}"
            if event["status"] != "certain"
            else None
        )
        parent: tuple[FactRecord, ...] = ()
        for fact_kind, field in (
            (FactKind.CONTACT_KIND, "kind"),
            (FactKind.CONTACT_SUBTYPE, "subtype"),
        ):
            source = FactSource(table, row_id, kind, field)
            label = event[field]
            if fact_kind == FactKind.CONTACT_KIND and label == "unknown":
                label = None
            candidate = (
                Candidate(label, source, score=event.get("confidence"))
                if label is not None
                else None
            )
            fact = projection.add(
                fact_kind,
                subject,
                source,
                value=label if reason is None else None,
                candidates=(candidate,) if candidate is not None else (),
                prediction=candidate,
                reason=reason or f"{fact_kind}_missing",
                excluded=excluded,
                dependencies=parent,
                blocked_by=parent if parent and label is None else (),
                metadata=metadata,
            )
            if fact_kind == FactKind.CONTACT_KIND:
                contacts[row_id] = fact
                parent = (fact,)
    return contacts


def project_hitters(projection: Projection, contacts: dict[int, FactRecord]) -> None:
    for row in projection.tables.get("shot_hitter_estimates", ()):
        contact = contacts[row["ball_event_id"]]
        kind = SourceKind(row["evidence_json"]["source"])
        table, row_id = "shot_hitter_estimates", row["id"]
        source = FactSource(table, row_id, kind, "local_player_id")
        candidates = []
        best = None
        for index, item in enumerate(row["candidates_json"]):
            stored = FactSource(table, row_id, kind, f"candidates_json/{index}")
            score = item.get("score")
            if index == 0 and row["best_score"] is not None:
                score = row["best_score"]
            candidate = Candidate(
                item["local_player_id"],
                stored,
                score,
                row["margin_to_second"] if index == 0 else None,
            )
            candidates.append(candidate)
            if index == 0 and score is not None:
                best = candidate
        value = (
            row["local_player_id"] if row["resolution_status"] == "resolved" else None
        )
        projection.add(
            FactKind.SHOT_HITTER,
            contact.subject,
            source,
            value=value,
            prediction=best,
            candidates=candidates,
            reason=row["rejection_reason"] or "hitter_unresolved",
            excluded=contact.exclusion_reason,
            dependencies=(contact,),
            metadata={
                "resolution_status": row["resolution_status"],
                "rule_version": row["rule_version"],
                "local_player_index": row["local_player_index"],
            },
        )


def _project_identities(projection: Projection) -> dict[int, FactRecord]:
    records = {}
    for row in projection.tables.get("player_identity_maps", ()):
        evidence = row["evidence_json"]
        kind = {
            "auto_link": SourceKind.AUTO_LINK,
            "annotation": SourceKind.ANNOTATION_IDENTITY,
        }.get(evidence.get("source"), SourceKind.UNKNOWN)
        row_id = row["id"]
        source = FactSource("player_identity_maps", row_id, kind, "global_player_id")
        subject = projection.subject(
            row["clip_id"],
            frame=row["start_frame"],
            end_frame=row["end_frame"],
            local_player_id=row["local_player_id"],
            identity_key=f"identity/{row_id}",
        )
        stored = row["global_player_id"]
        candidate = (
            Candidate(stored, source, evidence.get("score"), evidence.get("margin"))
            if stored
            else None
        )
        records[row_id] = projection.add(
            FactKind.PLAYER_IDENTITY,
            subject,
            source,
            value=stored if row["resolution_status"] == "resolved" else None,
            prediction=candidate,
            candidates=(candidate,) if candidate else (),
            reason=evidence.get("reason") or "identity_unresolved",
            metadata={
                "mapping_version": row["mapping_version"],
                "resolution_status": row["resolution_status"],
                "stored_source_kind": evidence.get("source"),
            },
        )
    return records


def project_pairs(projection: Projection) -> dict[int, tuple[FactRecord, FactRecord]]:
    identities = _project_identities(projection)
    held_by_clip: dict[int, list[FactRecord]] = defaultdict(list)
    for record in identities.values():
        if record.decision == Decision.HELD:
            held_by_clip[record.subject.clip_db_id].append(record)

    pairs = {}
    for row in projection.tables.get("team_pair_assignments", ()):
        evidence = row["evidence_json"]
        row_id = row["id"]
        subject = projection.subject(
            row["clip_id"],
            frame=row["start_frame"],
            end_frame=row["end_frame"],
            identity_key=f"pair/{row_id}",
        )
        members = tuple(
            identities[value]
            for key in ("first_identity_map_id", "second_identity_map_id")
            if (value := row[key]) is not None
        )
        pair_reason = evidence.get("pair_missing_reason")
        blockers = members
        if not members and pair_reason == "global_identity_unresolved":
            blockers = tuple(
                item
                for item in held_by_clip[row["clip_id"]]
                if item.subject.frame is not None
                and item.subject.end_frame is not None
                and item.subject.frame < row["end_frame"]
                and row["start_frame"] < item.subject.end_frame
            )
        metadata = {
            "court_side": row["court_side"],
            "assignment_version": row["assignment_version"],
            "global_player_ids": evidence.get("global_player_ids"),
        }
        table = "team_pair_assignments"
        source = FactSource(table, row_id, SourceKind.COURT_PAIR, "pair_key")
        pair_candidate = (
            Candidate(row["pair_key"], source)
            if pair_reason and row["pair_key"]
            else None
        )
        pair = projection.add(
            FactKind.COURT_PAIR,
            subject,
            source,
            value=row["pair_key"] if not pair_reason else None,
            prediction=pair_candidate,
            candidates=(pair_candidate,) if pair_candidate else (),
            reason=pair_reason or "pair_unresolved",
            dependencies=members,
            blocked_by=blockers,
            metadata=metadata,
        )
        source = FactSource(table, row_id, SourceKind.COURT_PAIR, "scoring_team")
        value = row["scoring_team"]
        votes = {
            anchor["server_team"]
            for anchor in evidence.get("anchors", ())
            if anchor.get("server_team") in ("A", "B")
            and sorted(anchor.get("serving_members", ()))
            == sorted(evidence.get("global_player_ids") or ())
            and evidence.get("global_player_ids")
        }
        candidates = tuple(
            Candidate(vote, replace(source, field="evidence_json/anchors"))
            for vote in sorted(votes)
        )
        if value is not None and value not in votes:
            candidates = (Candidate(value, source), *candidates)
        reason = evidence.get("scoring_team_missing_reason")
        team = projection.add(
            FactKind.SCORING_TEAM,
            subject,
            source,
            value=value
            if not reason and row["resolution_status"] == "resolved"
            else None,
            prediction=candidates[0] if len(candidates) == 1 else None,
            candidates=candidates,
            reason=reason or "scoring_team_unresolved",
            dependencies=(pair,),
            blocked_by=(pair,),
            metadata=metadata,
        )
        pairs[row_id] = (pair, team)
    return pairs


def _landing(
    projection: Projection,
    row: Record,
    contact: FactRecord,
) -> FactRecord:
    table = "shot_geometry_features"
    landing_source = row["landing_source_kind"]
    kind = {
        "observed": SourceKind.GEOMETRY_OBSERVED,
        "estimated": SourceKind.GEOMETRY_ESTIMATED,
    }.get(landing_source, SourceKind.GEOMETRY)
    source = FactSource(table, row["id"], kind, "landing_result")
    quality = row["quality_json"]
    result = row["landing_result"]
    nominal = quality.get("line_call_nominal")
    margin = row["line_margin_m"]
    first = (
        Candidate(result, source, margin=margin)
        if result in LINE_RESULTS
        else Candidate(
            nominal,
            replace(source, field="quality_json/line_call_nominal"),
            margin=margin,
        )
        if nominal in LINE_RESULTS
        else None
    )
    candidates = ((first,) if first is not None else ()) + tuple(
        Candidate(value, replace(source, field="quality_json/line_call_candidates"))
        for value in quality.get("line_call_candidates", ())
        if first is None or value != first.value
    )
    missing = row["landing_missing_reason"]
    excluded = contact.exclusion_reason or (
        missing
        if missing in LANDING_OUTSIDE
        else "landing_not_applicable"
        if result == "not_applicable" and missing is None
        else None
    )
    reason = (
        missing
        or quality.get("landing_context_reason")
        or ("landing_uncertain" if result == "uncertain" else None)
        or (
            "landing_estimated"
            if landing_source == "estimated"
            else "landing_unresolved"
        )
    )
    return projection.add(
        FactKind.LANDING_RESULT,
        contact.subject,
        source,
        value=result
        if landing_source == "observed" and result in LINE_RESULTS
        else None,
        prediction=first,
        candidates=candidates,
        reason=reason,
        excluded=excluded,
        dependencies=(contact,),
        metadata={
            "landing_source_kind": landing_source,
            "first_bounce_frame": row["first_bounce_frame"],
            "landing_region": quality.get("landing_region"),
            "line_margin_m": margin,
            "landing_xyz_m": [row.get(f"first_bounce_{axis}_m") for axis in "xyz"],
            "qa_exclusion_reason": "qa_landing_result_out_both"
            if result == "out_both"
            else None,
            "definition_version": row["definition_version"],
            "profile_id": row["profile_id"],
        },
    )


def _nominal_bins(row: Record, profile: CourtNetProfile | None) -> dict[str, str]:
    quality = row["quality_json"]
    landing, contact = (
        quality.get("landing_analysis_xyz_m"),
        quality.get("contact_analysis_xyz_m"),
    )
    match_format = quality.get("match_format")
    if (
        profile is None
        or landing is None
        or row["landing_depth_m"] is None
        or match_format not in ("singles", "doubles")
    ):
        return {}
    width = (
        profile.singles_width_m
        if match_format == "singles"
        else profile.doubles_width_m
    )
    bins: dict[str, str] = representative_landing_bins(
        landing[0],
        row["landing_depth_m"],
        half_width=width / 2,
        contact_x=contact[0] if contact is not None else None,
        radius=profile.ball_radius_m,
    )
    return bins


def _project_bins(
    projection: Projection,
    row: Record,
    contact: FactRecord,
    landing: FactRecord,
    profile: CourtNetProfile | None,
) -> None:
    quality = row["quality_json"]
    zone = quality.get("contact_zone") or {}
    zone_value = zone.get("zone")
    zone_reason = zone.get("missing_reason")
    source = replace(
        landing.source, kind=SourceKind.GEOMETRY, field="quality_json/contact_zone/zone"
    )
    nominal_zone = nearest_contact_zone(
        ContactZoneEvidence(zone_value, zone_reason), row.get("contact_y_m")
    )
    zone_candidate = (
        Candidate(nominal_zone, replace(source, field="contact_y_m"))
        if nominal_zone is not None and zone_value is None
        else None
    )
    projection.add(
        FactKind.CONTACT_ZONE,
        contact.subject,
        source,
        value=zone_value,
        prediction=zone_candidate,
        candidates=(zone_candidate,) if zone_candidate else (),
        reason=zone_reason or "contact_zone_not_generated",
        excluded=contact.exclusion_reason,
        dependencies=(contact,),
    )
    nominal = _nominal_bins(row, profile)
    for kind in (
        FactKind.LANDING_LANE,
        FactKind.LANDING_DEPTH,
        FactKind.LANDING_COURSE,
    ):
        axis = kind.value
        stored = row["bins_json"].get(axis)
        evidence = quality.get("landing_bin_evidence", {}).get(axis, {})
        source = replace(landing.source, field=f"bins_json/{axis}")
        first = (
            Candidate(stored, source)
            if stored is not None
            else Candidate(
                nominal[axis],
                replace(source, field="quality_json/landing_analysis_xyz_m"),
            )
            if axis in nominal
            else None
        )
        candidates = ((first,) if first is not None else ()) + tuple(
            Candidate(
                value,
                replace(
                    source, field=f"quality_json/landing_bin_evidence/{axis}/candidates"
                ),
            )
            for value in evidence.get("candidates", ())
            if first is None or value != first.value
        )
        landing_absent = (
            landing.hold_reason is not None and row["landing_source_kind"] is None
        )
        projection.add(
            kind,
            contact.subject,
            source,
            value=stored if row["landing_source_kind"] == "observed" else None,
            prediction=first,
            candidates=candidates,
            dependencies=(landing,),
            blocked_by=(landing,) if landing_absent else (),
            reason=evidence.get("held_reason")
            or (
                "landing_estimated"
                if row["landing_source_kind"] == "estimated"
                else (landing.hold_reason if landing_absent else None)
                or "landing_bin_unresolved"
            ),
            excluded=landing.exclusion_reason,
        )


def project_geometry(
    projection: Projection,
    contacts: dict[int, FactRecord],
) -> dict[int, list[FactRecord]]:
    profiles = {
        row["id"]: CourtNetProfile.from_record(row)
        for row in projection.tables.get("court_net_profiles", ())
    }
    result: dict[int, list[FactRecord]] = defaultdict(list)
    for row in projection.tables.get("shot_geometry_features", ()):
        contact = contacts[row["ball_event_id"]]
        landing = _landing(projection, row, contact)
        result[row["ball_event_id"]].append(landing)
        _project_bins(
            projection, row, contact, landing, profiles.get(row["profile_id"])
        )
    return result
