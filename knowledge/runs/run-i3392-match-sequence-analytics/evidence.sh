#!/usr/bin/env bash
# Extract three representative cell traces from metrics evidence JSON.
set -euo pipefail
jq -en --slurpfile rally "$1" --slurpfile win "$2" --slurpfile geometry "$3" '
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
  $rally[0] as $r | $win[0] as $w | $geometry[0] as $g |
  ([$r, $w, $g | .metric_snapshot.filters | [.mode, .generation]] | unique |
   if length != 1 or .[0][0] != "annotated_sequence"
   then error("Evidence scopes differ") else .[0][1] end) as $generation |
  (named($r; "video_000/clip_000"; "event/e001")) as $p |
  ($r.evidence[] | select(.group == "numerator_ball_event_ids" and .record.event.source_event_id == "e006") | .record) as $net |
  ($g.evidence[] | select(.group == "numerator_ball_event_ids") | .record) as $out |
  if ($r | cell | [.metric_id, .value]) != ["rally.contact_count", 4] or
     ($w | cell | [.metric_id, .numerator, .denominator, .lower_bound, .upper_bound]) != ["point.win_rate", 0, 0, 0, 1] or
     ($g | cell | [.metric_id, .numerator, .denominator]) != ["conditional.landing_geometry_out_rate", 1, 10] or
     $p.projection.facts.terminal_event_id.confirmed != "e007" or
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
    landing: {cell: ($g | cell), clip: $out.clip.clip_id, shot: ($out | event),
              bounce: [$out.annotation_evidence[] | event],
              geometry: [$out.geometry[] | {id, profile_id, flight_arc_id, landing_depth_m,
                                            first_bounce_frame, landing_result, landing_source_kind}]}
  } end |
  if (.win_rate.points | length) != 4 or .rally.terminal.cam0 == null
  then error("Expected point or terminal evidence missing") else . end
'
