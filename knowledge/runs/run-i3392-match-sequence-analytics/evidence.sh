#!/usr/bin/env bash
# Extract representative cell traces from one annotated sequence generation.
set -euo pipefail
jq -en --slurpfile rally "$1" --slurpfile win "$2" --slurpfile geometry "$3" \
  --slurpfile terminal "$4" --slurpfile unreturned "$5" --slurpfile service "$6" '
  def camera($source):
    $source.cameras[] | select(.camera_id == "cam0") | .source_frame;
  def event:
    {event_id: .event.id, source_event_id: .event.source_event_id,
     subtype: .event.subtype, frame: .source.clip_frame, cam0: camera(.source),
     frame_uncertainty: .event.frame_uncertainty, event_stream_id: .event.event_stream_id};
  def cell:
    .metric_snapshot | {id, metric_id, subject_id, value, numerator, denominator,
                        candidate_count, unknown_count, status, estimate_kind,
                        lower_bound, upper_bound, excluded_by_reason};
  def points:
    .evidence[] | select(.group == "support_match_sequence_point_ids") | .record;
  def named($source; $clip; $key):
    $source | points | select(.events[0].clip.clip_id == $clip and
                             .projection.projection_key == $key);
  def point:
    .projection.anchor_event_id as $anchor |
    {clip: .events[0].clip.clip_id, projection_id: .projection.id,
     point_id: .projection.point_id, key: .projection.projection_key,
     anchor_frame: .source.clip_frame, anchor_cam0: camera(.source),
     anchor_event: ([.events[] | select(.event.id == $anchor) | event] | first),
     facts: (.projection.facts | {point_start, point_end, score_after, winner_team,
                                 winner_side, terminal_event_id, terminal_cause}),
     supported_option_indices: [.options[] | select(.status == "supported") | .option_index],
     transition_ids: [.transitions[].id]};
  def paths($p):
    [$p.transitions[] | select(.option_id as $id | any($p.options[]; .id == $id and .status == "supported")) |
      . as $edge | ($p.options[] | select(.id == $edge.option_id)) as $option |
      {option_index: $option.option_index, server: .facts.server_team, winner: .facts.winner_team,
       attempts: [$option.evidence.serves[] | .attempt | {source_event_id, serve_number, result}]}] | unique;
  $rally[0] as $r | $win[0] as $w | $geometry[0] as $g |
  $terminal[0] as $t | $unreturned[0] as $u | $service[0] as $s |
  ([$r, $w, $g, $t, $u, $s | .metric_snapshot.filters | [.mode, .generation]] | unique |
   if length != 1 or .[0][0] != "annotated_sequence"
   then error("Evidence scopes differ") else .[0][1] end) as $generation |
  (named($r; "video_000/clip_000"; "event/e001")) as $p |
  ($r.evidence[] | select(.group == "numerator_ball_event_ids" and .record.event.source_event_id == "e006") | .record) as $net |
  ($g.evidence[] | select(.group == "numerator_ball_event_ids") | .record) as $out |
  (named($t; "video_000/clip_027"; "event/e001")) as $unclassified |
  (named($s; "video_000/clip_015"; "event/e001")) as $numbered |
  ([$u.metric_snapshot.filters.confirmation_evidence.by_route.unconfirmed.unknown_by_reason |
    .point_correspondence_unresolved, .point_opening_unobserved]) as $holds |
  if ($r | cell | [.metric_id, .value]) != ["rally.contact_count", 4] or
     ($w | cell | [.metric_id, .numerator, .denominator, .lower_bound, .upper_bound]) != ["point.win_rate", 0, 0, 0, 1] or
     ($g | cell | [.metric_id, .numerator, .denominator]) != ["conditional.landing_geometry_out_rate", 1, 10] or
     ($t | cell | [.metric_id, .value]) != ["rally.contact_count", 2] or
     ($u | cell | .metric_id) != "shot.unreturned_point_count" or $holds != [1, 1] or
     ($s | cell | [.metric_id, .denominator, .lower_bound, .upper_bound]) != ["serve.first_point_win_rate", 0, 0, 1] or
     $p.projection.facts.terminal_event_id.confirmed != "e007" or
     $unclassified.projection.facts.terminal_cause.confirmed != null or
     $unclassified.projection.facts.terminal_event_id.confirmed != "e004" or
     ($numbered.projection.attempts.e014.facts.number.candidates | sort) != [1, 2] or
     ([$net.geometry[].landing_missing_reason] | index("net_stopped")) == null or
     ([$out.geometry[] | select(.landing_source_kind == "observed") | .first_bounce_frame] | index(640)) == null
  then error("Representative evidence differs")
  else {
    generation: $generation,
    rally: {cell: ($r | cell), point: ($p | point),
            counted_contacts: [$r.evidence[] | select(.group == "numerator_ball_event_ids") | .record | event],
            terminal: ($p.events[] | select(.event.source_event_id == "e007") | event),
            missing_landing: [$net.geometry[] | {id, flight_arc_id, first_bounce_frame, landing_missing_reason}]},
    win_rate: {cell: ($w | cell), points: [
      named($w; "video_000/clip_011"; "event/e001"),
      named($w; "video_000/clip_033"; "event/e001"),
      named($w; "video_000/clip_039"; "event/e014"),
      named($w; "video_000/clip_039"; "window/458") | point]},
    rally_with_held_cause: {cell: ($t | cell), point: ($unclassified | point),
      terminal: ($unclassified.events[] | select(.event.source_event_id == "e004") | event)},
    unreturned_points: {cell: ($u | cell), points: [
      named($u; "video_000/clip_039"; "event/e014"),
      named($u; "video_000/clip_039"; "window/458") | point]},
    service_rate: {cell: ($s | cell), point: ($numbered | point),
      attempt: $numbered.projection.attempts.e014,
      source: ($numbered.events[] | select(.event.source_event_id == "e014") | event),
      paths: paths($numbered), role_alternatives_at_clip_027: paths($unclassified)},
    landing: {cell: ($g | cell), clip: $out.clip.clip_id, shot: ($out | event),
              bounce: [$out.annotation_evidence[] | event],
              geometry: [$out.geometry[] | {id, profile_id, flight_arc_id, landing_depth_m,
                                            first_bounce_frame, landing_result, landing_source_kind}]}
  } end |
  if (.win_rate.points | length) != 4 or (.unreturned_points.points | length) != 2 or
     .rally.terminal.cam0 == null or .rally_with_held_cause.terminal.cam0 == null or
     (.service_rate.role_alternatives_at_clip_027 | map(.server) | unique) != ["A", "B"]
  then error("Expected point or terminal evidence missing") else . end
'
