# Tennis scene analytics

The analytics store gives ingest, hitter estimates and geometry a shared PostgreSQL schema. It also defines the versioned metric dictionary and the CLI for inspecting persisted evidence.

## Local PostgreSQL 17

Run the commands from the repository root.

```bash
uv sync --locked --no-group gpu --group cpu
docker compose up -d --wait
export DATABASE_URL='postgresql+psycopg://tennis_analytics:tennis_analytics@127.0.0.1:5432/tennis_analytics'
.venv/bin/python -m alembic upgrade head
.venv/bin/python -m src.tennis_scene.analytics db check
```

Compose accepts `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` and `POSTGRES_PORT`. The development defaults are `tennis_analytics` for the first three and `5432` for the port, which is bound to loopback. Update `DATABASE_URL` when changing these values. PostgreSQL initializes the database and credentials when the named volume is first created. `docker compose down` stops the service and retains the volume.

The CLI also accepts `db upgrade [revision]` and `db downgrade [revision]`, with defaults of `head` and `base` respectively. Revision `0008` accepts `medium` outcome GT confidence. A downgrade to `0007` stops if there are `medium` labels or active snapshots using the `medium` threshold, `reference_below_high`, or `geometry_line_call_reference`. Revisions `0006` and `0007` archive earlier active snapshots and restore them on compatible downgrades. A downgrade to `0006` stops if it finds Auto score ingests, scores or active snapshots with newer policies or definitions. A downgrade to `0005` stops if it finds rule points, predictions, serve attempts or incompatible snapshots. Downgrading revision `0005` to `0004` keeps the C1 outcome GT tables and converts compatible GT snapshots to C1's policy format. The downgrade reports counts and stops if it would lose non-GT inputs, predicted streams, new estimate types, new metric definitions or fact-specific restrictions. Restore a pre-upgrade backup or use a separate database in those cases. Downgrading past revision `0002` requires a database without `itf_linear` profiles. Downgrading to `base` drops the analytics tables and their data. `db check` checks the revision and Alembic's model comparison.

## Schema and writes

Revision `0017_annotation_names` renames the annotation vocabulary in place and preserves row IDs, annotation evidence, and the separate Web access schema. Applied revisions retain their original column names and values as the migration history for deployed databases. The Alembic version row stores the original bytes and snapshot references for renamed fact policies so a downgrade can restore their exact digests. After upgrading a populated database, regenerate positioning and statistics for each served match and republish its summary. The input fingerprints include the renamed fields. [Web deployment procedure](../../tennis_web/deployment/README.md#既存-db-の分析スキーマを更新する)

Revision `0018_nullable_gt_winner` lets `outcome-gt store` preserve a point label with an unresolved winner team or court end. Downgrading to `0017_annotation_names` requires every stored label to have both values.

Use the SQLAlchemy models and the shared `analytics_engine()` to read and write rows. The models set `updated_at` on SQLAlchemy updates. Set it explicitly for direct SQL updates. Commit a new Alembic revision for schema changes. The initial revision records its own DDL so it can replay independently of future model edits. [Models](db/models.py) · [Connection settings](db/connection.py)

- `organizations`, `teams`, `users` and `team_memberships` define the access boundary. Every domain row has a required `owner_team_id`, a `visibility` default of `team`, and timezone-aware timestamps. Domain foreign keys carry ownership and also carry clip, source or sport when both sides have that scope. The CLI is a database operator tool. Its owner filter selects rows, and runtime access policies belong to the Web API.
- An ingest run is unique by team, dataset, video, input SHA-256 values and the schema and definition versions. The uniqueness also covers a missing manual supplement. A clip has a database primary key `id` and the match-scoped string `clip_id`. Referencing tables use the database key.
- GT and Hybrid require the `projects.json` SHA-256 and each clip's annotation and scene NPZ SHA-256. Auto uses the pinned observation assembly and its own derived input digest.
- Event identity within a clip comes from `source_event_id`. Each event requires a stream and an explicit `statistical_eligible` value. `adopted` records whether the detailed event stream adopted the annotation. `in_point` records eligibility in the point context. The first bounce after a service let can be adopted with `in_point=false`. An excluded annotation requires `excluded_reason` and can preserve its original labels in `provenance_json`. Rule and model events have `adopted=NULL`. Hitter estimates record their source in `evidence_json`. Revision `0005` backfills annotation streams and hitter sources where the stored pins and coverage establish their lineage. Legacy rows with missing lineage remain readable in exports. Reingest the pinned release and rerun the applicable evidence writers before aggregating those rows.
- A point stores the clip-local `point_key` and the match-level `match_point_key`. Overlapping clips of the same point share `MatchPointId(match_context_id, match_point_key)`. A NULL match point key means identity is unresolved. Terminal cause and forced/unforced assessment keep their respective provenance. Derivation from annotations and confirmed scores permits `net_error` and `double_fault`. Other known causes require manual confirmation. Use `unknown` as both cause and source while unresolved.
- Geometry and crossings link to the clip that owns the underlying arcs and events. Landings have `landing_source_kind` of `observed` or `estimated`, with the bounce frame as evidence. A missing landing requires a reason and NULL landing measurements. An observed-landing metric selects `landing_source_kind='observed'`. A crossing records the court/net profile used and its source kind. A non-crossed status has NULL crossing coordinates and times. A speed window can record separate incoming and outgoing frame lists.
- `player_identity_maps`, `team_pair_assignments` and `serve_attempts` hold the identity, pair and attempt evidence described below. A serve attempt's optional shot belongs to its point and clip. `metric_snapshots` stores aggregates with the evidence listed by the metric dictionary.

The metric dictionary defines counting units, applicable subjects, filters and coverage. Binned results supply `filters.bins` as a mapping from dimension to bin ID and carry a `bin_version`. Conditional shot error rates also require `filters.shot_role` of `serve`, `return`, `rally` or `non_serve`. The serve population uses resolved faults and legal numbered attempts. The other populations use immediate legal or net/out outcomes for the selected non-serve roles. Candidate counts partition into resolved, unknown and explicitly excluded cases. Resolved cases form the independent denominator. A zero denominator gives coverage status `unavailable`. With a positive denominator, zero unknowns means `complete` and any unknowns mean `partial`. New snapshots supply `estimate_kind` and an input policy explicitly. [Metric dictionary and record contract](metrics.py)

Each definition lists the count relation and required numerator and denominator evidence keys. For a positive denominator, both groups in `source_ids` contain unique IDs matching their respective counts. A confirmed zero numerator has an empty numerator group. For point counts and rates, use one representative persisted point row per canonical match point. Deduplicate `MatchPointId` values by subject and bin before selecting those rows. Rally length uses contacts as numerator evidence and points as denominator evidence. `insert_metric_snapshot()`, ORM inserts and updates, and CLI reads all apply `MetricRecord` validation. [Snapshot writer](db/snapshots.py)

## Audit and ingest a match

```bash
match="$PWD/data/tennis_multiview/matches/match_001"
inputs=(--match-directory "$match")
.venv/bin/python -m src.tennis_scene.analytics audit "${inputs[@]}" > match-audit.json
.venv/bin/python -m src.tennis_scene.analytics audit "${inputs[@]}" --format csv > match-audit.csv
.venv/bin/python -m src.tennis_scene.analytics ingest "${inputs[@]}" --owner-team 1
```

`audit` runs without a configured `DATABASE_URL`. `ingest` requires a migrated database and an owner team and returns the ingest-run and match-context IDs. Pass `--manifest-sha256` to pin the match manifest and `--annotation-sha256` to pin the four match annotation files. The database field `match_manifest_sha256` holds the match manifest digest. `clips.scene_schema_version` identifies the exported scene format.

- Ingest checks the clip metadata, adopted scene index, original event labels and the corresponding component arrays. The media and export references agree with the match inventory. Run `python -m src.tennis_scene.match_manifest verify "$match"` to hash the complete match and verify the adopted dependency chains before admitting the data.
- The score ledger must name the same clips, camera origins and clip bounds as the reconstruction. Time and camera-offset comparisons use an absolute tolerance of 1 ns. Confirmed points use the match scoring rules and service order. A missing, auto, unknown or multiple-point score breaks the chain. A confirmed clip after such a break needs an anchor. A `not_point` clip passes the previous score through.
- Equal source intervals or overlapping intervals with a matching certain in-point event identify duplicate confirmed clips. A shared bounce or rally contact can identify a clip that starts after the serve. The event labels and source times must agree within the combined half-frame sampling tolerance. The saved scores must agree. The first source interval supplies the shared match point key and the score advances once. The audit lists canonical points observed in multiple splits under `cross_split_point_keys`.
- An overlapping clip with the same before-count and insufficient shared evidence retains its clip-local confirmed score. Its canonical point key is NULL, and `point_identity_hold` records the reason and candidate clips. Such clips are listed in `pending_point_identity_clip_ids`. A confirmed clip supplies a point association for eligible events. Point boundaries stay unresolved when the input provides only clip bounds.
- The audit reports `reached_match_end` when a confirmed score reaches the end under the scoring rules. `match_complete` requires a continuous ledger from the opening score, with connected points, resolved identities and a confirmed final score.
- A certain terminal `net_fault` linked to a certain non-serve contact can establish `net_error` when the contact side and the confirmed winner agree. A receiver win with two explicit certain service faults can establish `double_fault`. Service lets replay the same attempt and their bounces stay outside the point. The audit reports unresolved terminal causes as `unknown` and unresolved error assessments as `undetermined`.
- The availability denominator is the full clip inventory. An observed zero for an event count is available. CSV contains the same summary, column and clip records as JSON, with `section`, `key` and `data` columns. Structured `data` cells are JSON.
- Repeating the same input hashes for the same team and ingest definition returns the existing run. Different input hashes or a new ingest definition create a run with its own export. Ingest definition `4` saves the release, scene and event component pins on each annotation event and retains the verified camera origins. Reingest earlier runs for statistics with this lineage contract.

### Manual supplement

Pass `--manual-supplement` to `audit` or `ingest`. JSON uses `{"version": 1, "points": [...]}`. CSV uses a header with the same row fields and a JSON array in each populated `serve_attempts` cell.

```json
{
  "version": 1,
  "points": [
    {
      "clip_id": "match_001/clip_000",
      "point_key": "point",
      "reviewer": "reviewer-id",
      "terminal_cause": "out_wide",
      "error_assessment": "forced",
      "note": "Checked the end of the point from two views",
      "serve_attempts": [
        {"serve_number": 1, "replay_index": 0, "result": "in"}
      ]
    }
  ]
}
```

`clip_id`, `point_key` and `reviewer` are required. Provide at least one cause, assessment, point bound or attempt. A manual terminal cause uses one of the known values in the [metric dictionary](metrics.py). Error assessments use `forced`, `unforced` or `undetermined`. Enter one review per canonical match point. A reviewed cause or assessment applies to all of its clip copies with `manual_confirmed` provenance. Optional `start_frame` and `end_frame` give inclusive clip-local point bounds and apply to the reviewed clip. They must contain its in-point annotated events. A confirmed end frame gives the statistics generator a boundary for checking the terminal contact and its coverage.

List consecutive serve attempts in chronological order. Each attempt requires a `result` of `in`, `fault`, `let` or `unknown`. Optional fields are `serve_number` (1 or 2), `replay_index` (starting at 0), `source_event_id` (an in-point annotated serve from that clip) and `fault_cause` (text for a fault). A let keeps the serve number and advances the replay index. Use null or omit an optional field when its value is unresolved. Confirmed attempts are stored against the reviewed clip and point.

A confirmed second-serve fault requires a receiver win, and a known terminal cause for that point must be `double_fault`. When a manual `double_fault` row also supplies attempts, it must include confirmed faults explicitly numbered 1 and 2. Supply a cause-only review when the serve attempts are unavailable. Serve fault details, including a net fault, belong in `fault_cause`. The CLI validates the review against the confirmed score and applicable annotation-derived cause before ingest.

## CLI queries and export

```bash
.venv/bin/python -m src.tennis_scene.analytics metrics list
.venv/bin/python -m src.tennis_scene.analytics metrics export --format json
.venv/bin/python -m src.tennis_scene.analytics query ball_events --owner-team 1 --limit 20 --format csv
.venv/bin/python -m src.tennis_scene.analytics export --ingest-run 1 --owner-team 1 > run.json
.venv/bin/python -m src.tennis_scene.analytics export --match-context 1 --format csv --output-dir match-csv
```

The metric dictionary supports JSON and CSV and runs without `DATABASE_URL`. Query accepts a domain table, an optional database row `--id`, an optional numeric `--owner-team` and an optional positive `--limit`. Omit the owner filter to query all accessible rows.

A scoped export reads a single database snapshot. It includes the selected run or match, its descendant rows, the match's ingest provenance and referenced court profiles. JSON goes to stdout and CSV writes one file per domain table into a new directory. Both use database ID order per table, UTC timestamps and deterministic JSON encoding. CSV uses JSON cells for objects and arrays. A `\N` cell represents NULL, and literal text starting with a backslash gains an extra backslash.

[Point outcomes and score reconstruction](point_outcome/README.md) runs the oracle and automatic event baselines and can export versioned predictions beside the ingested point ledger.

### Fact ledger

```bash
.venv/bin/python -m src.tennis_scene.analytics facts export --match-context 1 --owner-team 1 > facts.json
.venv/bin/python -m src.tennis_scene.analytics facts export --ingest-run 1 > run-facts.json
```

Select one match context or ingest run. An optional owner filter restricts the selected scope. The command reads one PostgreSQL snapshot, writes UTF-8 JSON to stdout, and prints `sha256=<hex>` to stderr. The digest covers every JSON byte, including the final newline. The envelope contains `schema_version` (`analytics_facts.v1`), `scope` and `records` in fact ID order. Python callers can use `facts.reader.read_facts` within their own repeatable-read transaction. The same reader serves every ingest mode, and an empty evidence table contributes zero rows.

Each record has an `id`, `kind`, `subject`, `source`, `decision` and optional `metadata`. The source is a table, row ID, source kind and column or JSON field path. The subject carries the match and clip database IDs, release clip ID, split and local frame when known. It includes the linked point, event, serve attempt or local track when available. An interval's end follows the source row's convention. Identity and pair intervals use an exclusive end. Copies of a match point and uniquely aligned contacts in overlapping clips share a subject `identity_key` while retaining their row IDs. Point keys come from the saved match point key or the uniquely bound reviewed score key. Cross-clip contacts match by kind and source time within half a frame from each view, inside the same point when known. Ambiguous matches keep local keys.

- `confirmed` means the source stored a resolved `value` for that fact.
- `held` carries a `hold_reason`. The `prediction` is a candidate with a value, source and any saved score or margin. Ordered hitter candidates, explicit nominal observations and a unique known candidate can provide a prediction. For ambiguous sequence or Auto score facts, the reader uses a connected path from the saved transitions. The prediction cites the selected transition or serve option. `metadata.prediction_path` records the weights and selected evidence for a weighted sequence or the index for an Auto transition in persisted order. A hold without a prediction carries a `prediction_missing_reason`, such as `no_candidate` or `ambiguous_sequence_link`.
- `not_applicable` carries an `exclusion_reason` for an out-of-scope observation, such as post-point contact or a net stop without a landing. `metadata.qa_exclusion_reason` identifies the current QA answer vocabulary limit for a resolved `out_both` call.

`dependencies` lists fact IDs in the same export. A `held` record has `chain=root` for a hold in its own evidence or `chain=inherited` when the held IDs in `blocking_dependencies` caused the hold. The reader checks unique IDs, in-scope references and an acyclic dependency graph, so the blocking edges reach a root. Source kinds form a closed vocabulary. It contains `annotation`, `rule`, `model`, `annotation_identity`, `auto_link`, `court_pair`, `geometry`, `geometry_observed`, `geometry_estimated`, `projects_json`, `manual_confirmed`, `derived_annotation_score`, `point_rule`, `auto_score`, `match_sequence`, `reviewed_opening_serve`, `continued_play`, `outcome_gt` and `unknown`. The reserved `vlm` kind has no rows in this version.

| Fact kind | Confirmed when stored | First candidate when held | Dependencies |
| --- | --- | --- | --- |
| `contact_kind`, `contact_subtype` | Certain, in-point, statistically eligible contact with the corresponding label. Annotation rows also require annotation adoption. | Saved label and optional event confidence | The subtype cites the contact kind |
| `shot_hitter` | `resolution_status=resolved` and a local track ID | First scored entry of `candidates_json`, with `best_score` and `margin_to_second` | Contact |
| `player_identity` | Resolved map with a global player ID | Stored global ID when available, with its score and margin | — |
| `court_pair`, `scoring_team` | Pair key with no pair hold, or resolved A/B assignment with no team hold | Stored key or A/B value and unambiguous saved votes from the serving and receiving rosters | Cited identity maps → pair → scoring team |
| `landing_result` | Observed `in`, `out_long`, `out_wide` or `out_both` | Saved result for estimated landings or `quality_json.line_call_nominal` for uncertain calls. The candidates include saved alternatives and the nominal margin. | Shot contact |
| `landing_lane`, `landing_depth`, `landing_course`, `contact_zone` | Stored observed landing bin or resolved contact zone | Stored estimated bin, or the existing bin edges applied to the saved nominal landing or contact coordinate | Landing or shot contact |
| `point_correspondence` | Sequence row with `evidence.same_point=true` | None | — |
| `point_server_team`, `point_server_pair`, `point_server_player`, `point_winner`, `point_winner_pair`, `terminal_cause`, `score_before`, `score_after` | Saved resolution with no source hold. `unknown` and `other` terminal causes stay held. | A saved point or sequence candidate. A bound Human Annotation score and the outcome GT cite their own sources per release. | Sequence correspondence, sequence server pair for the server player, or the A/B assignment cited by a rule outcome |
| `serve_number`, `serve_result` | Stored number and resolved result, each evaluated separately | A single known value from saved sequence or overlapping observations, or a saved service-box call for an unresolved result | Sequence correspondence, prior attempt, shot contact or landing where applicable |
| `serve_replay_index` | — | Competing replay values from the saved overlapping observations | Shot contact |

The field paths distinguish the normal point rows, sequence candidates, reviewed score bindings, and GT releases. A held raw inference remains available alongside a bound reviewed value. A terminal cause uses the saved terminal contact when available and the saved point end frame otherwise. A rule hold retains the specific cause reason or the general rule hold if that is the available evidence. The `gt_terminal_cause_undetermined` code preserves a reviewer’s explanation in `metadata.undetermined_reason`. Selection of a statistics denominator, practical route, QA split or question window belongs to those readers. In particular, a resolved rule winner can be tagged as inferred by statistics, and practical line calls can refer to an observed landing whose line call remains uncertain.

Video QA also reads `contact_court_side`, `first_bounce`, `net_crossing_time` and `player_position_zone`. The first bounce carries a frame and its time. A held line call can accompany a confirmed bounce time. An estimated bounce or crossing is held. Player zones cite the position sample for each slot at a shot or serve contact.

The pair projection follows saved identity-map references. S3 holds with `global_identity_unresolved` and absent participant references remain roots because the saved interval gives a reason without identifying eligible tracks. A missing identity producer in a legacy row uses `unknown`. An unsupported recorded producer or fact vocabulary value raises an error.

In a reviewed sequence, the selected score binding names the opening server's S3 pair and the receiving pair. The ledger partitions each matching S3 team interval at the verified point bounds. The confirmed segment cites `reviewed_opening_serve`, the score label, the opening event and the opening assignment. An interval outside the verified point keeps its saved observation. When the opening anchor is the only known boundary, the adopted span reaches only as far as the saved point frames allow. The audit counts the reviewed binding as same-source evidence. Select `--statistics-mode annotated_sequence` to read the annotation-only scope of the same database. `--terminal-gt-sha256` identifies a stored reviewed binding when more than one release is available.

`shot_outcome` records the selected immediate outcome of a non-serve contact. The point/shot binding supplies the deciding contact for a terminal result. A decisive observed geometry call can supply an independent result for a shot rate. A result derived from `continued_play` supplies a held `legal` prediction and cites the in-point reply sequence. When the reference reuses that sequence, the audit counts it as same source. This prediction then has no independently measured policy decision and can be read as an unverified estimate.

#### Hold reasons and upstream causes

A held record carries `hold_origin` with the decision `stage`, the triggered `rule` code, applicable `thresholds`, saved `observations`, and `upstream_reason_codes`. The rule code matches the record's `hold_reason`. The upstream codes trace the clip-local rule and any blocking facts. Multiple hypotheses can supply different codes. A record without enough saved evidence carries `hold_origin_missing_reason`.

For series facts, `options` preserves each reviewed hypothesis with its local outcome, serve trials and contact timing. Auto supplies `local_outcome`, score observations and its recorded transition weights. Transitions identify the winner, scores and edge costs or weights. `local_winner_resolved` describes whether the local rules agree on a winner's court side. `sequence_propagated_only` indicates a held score with a locally decided winner, a resolved A/B winner and uncertainty carried by the score series. `ranking` shows the supported best transitions. `prediction_selection` names the method used for a prediction or the method that left a tie unresolved. `tied` records a tie in that ranking. When a weighted Auto tie agrees on the requested value, the value can still be predicted. Legacy Auto rows without weights use the first feasible transition in stored order. A single saved value, a nominal position and a ranked candidate carry their respective selection methods.

Role mapping holds cite the saved A/B mapping reason. Score holds on an interrupted Auto chain include a `score_stop` reference and the saved reason at the first blocking point or empty clip.

A timing fit rejection records `timing_comparison` inside the saved contact or first-bounce observations. It includes the raw time sigma and normalized velocity change used by the rule, alongside the timing precision. `timing_failed_checks` lists the conditions that triggered the hold. Zero precision rejects before the two comparisons and leaves both values null. The fitted position's window-limited `time_error_s` describes positional uncertainty.

| Code | Trigger | Criterion | Decision code |
| --- | --- | --- | --- |
| `contact_probable`, `contact_uncertain`, `contact_status_missing`, `contact_not_statistically_eligible` | An in-point contact lacks the required certainty or eligibility. | Status `certain` and statistical eligibility are required. | [project_contacts](facts/observations.py) |
| `contact_kind_missing`, `contact_subtype_missing` | The saved contact lacks the requested label. | A known kind or a present subtype is required. | [project_contacts](facts/observations.py) |
| `contact_court_side_unresolved`, `contact_side_unknown`, `hitter_side_unknown`, `court_side_undecided` | The relevant contact, hitter or point role has no usable court end or role frame. | End is −1 or +1. Role mapping also requires a known frame. | [project_contact_side](facts/spatial.py), [point rules](point_outcome/rules.py), [geometry](geometry.py), [resolve_rule_teams](point_outcome/rule_evidence.py) |
| `ball_3d_invalid`, `no_valid_player`, `sparse_ball_observations` | Hitter search lacks ball or player evidence, or the sole ball sample is away from the event frame. | At least one valid ball and player sample. A single ball sample must be at the event frame. | [hitter decision](hitter.py) |
| `too_far`, `root_only_low_confidence` | The best hitter exceeds reach or is supported only by the player's root. | Normalized distance ≤ 1. Wrist reach 1.30 m. Root reach 1.85 m. Confirmation requires a wrist. | [hitter decision](hitter.py) |
| `competing_players`, `same_side_competing_players` | The two highest-scoring hitters are too close in score. | Minimum score margin 0.18. The first candidate is the highest saved score. | [hitter decision](hitter.py) |
| `high_time_uncertainty`, `net_area_ambiguous`, `side_mismatch`, `player_side_unavailable`, `same_side_competitor_wrists_missing`, `hitter_unresolved` | Hitter timing, court side or landmark support fails, or a historical row lacks resolution evidence. | Timing uncertainty ≤ 0.10 s. Net zone 0.70 m. Court-end deadband 0.15 m. Wrist and same-end rival checks use the saved evidence window. | [hitter decision](hitter.py), [project_hitters](facts/observations.py) |
| `mixed_track_gap`, `identity_unresolved` | An identity sidecar has an unlabeled interval or no resolved global ID. | Use the pinned sidecar's identity status and purity. | [identity spans](identity/pairs.py), [identity facts](facts/observations.py) |
| `no_common_appearance`, `below_min_score`, `one_to_one_conflict`, `below_min_margin`, `no_anchored_cluster` | Automatic linking has no comparable appearance for the track, a weak best match, a match taken by another player in the clip, a close alternative, or no cluster anchored to a registered player. | A one-to-one assignment at or above the configured minimum score and margin, or membership in an anchored cluster. | [player linking](../player_identity/linking.py) |
| `duplicate_gt_id_in_clip`, `unverified_observed_frames`, `no_selected_observations` | The evaluation identities assign one ID to several tracks in the clip, leave observed frames unlabeled, or cover no observed frame of the track. | One ID supports every observed frame of the track and belongs to that track alone. | [evaluation identities](../player_identity/remap_tracking.py) |
| `court_roster_incomplete`, `court_roster_not_stable`, `global_identity_unresolved`, `duplicate_global_identity`, `pair_unresolved` | The court roster is incomplete, too brief or lacks a unique ID for each member. | Each end has the configured number of distinct players outside the 0.35 m deadband for at least max(2, ceil(fps × 0.25 s)) frames. V2 bridges up to 0.25 s with matching maps and no feasible crossing at 12 m/s. | [stable_roster_spans](identity/pairs.py) |
| `court_pair_unresolved`, `scoring_team_unresolved`, `court_side_team_conflict` | A pair cannot be mapped to A/B, or the mapped ends contradict the observed ends. | Exactly one covering pair, a resolved team, and consistent end equality. | [resolve_rule_teams](point_outcome/rule_evidence.py), [project_pairs](facts/observations.py) |
| `no_confirmed_scoring_anchor`, `conflicting_scoring_anchors`, `conflicting_match_rosters` | Team mapping has no anchor, competing A/B votes or conflicting rosters. | One match partition, at least one related anchor and one unanimous vote per roster. | [resolve_teams](identity/pairs.py) |
| `tracking_gap`, `unknown_event`, `ambiguous_event_order` | A flight crosses a tracking or annotation gap, an unknown event or overlapping event windows. | The required flight interval must have coverage and ordered event bounds, or satisfy the bounded-flight checks. | [landing event](geometry.py), [tracking_hold and link_hold](point_outcome/evidence.py) |
| `point_truncated`, `landing_unavailable`, `no_landing`, `first_bounce_unobserved` | The flight ends or the point boundary occurs before a usable bounce. | A supported first bounce in the flight is required. | [landing event](geometry.py), [point rules](point_outcome/rules.py), [project_bounce](facts/spatial.py) |
| `landing_estimated`, `landing_uncertain`, `landing_unresolved`, `landing_bin_unresolved` | Landing or bin is estimated, uncertain or unavailable. | A confirmed landing or bin uses an observed source and a known value. | [landing facts](facts/observations.py) |
| `net_crossing_estimated`, `measurement_estimated` | Model-derived crossing time, contact height or outgoing speed lacks measured support. | Confirmation requires the recorded source `observed`. | [crossing facts](facts/spatial.py), [measurement facts](facts/observations.py) |
| `line_boundary_spanned`, `opponent_half_ambiguous`, `contact_x_side_unresolved`, `landing_x_side_unresolved`, `service_box_side_unknown` | Landing uncertainty spans the relevant line or half, or the service or course side is indistinguishable. | The uncertainty box must give a single line call. Opponent half requires y − error > 0. X side requires the whole X interval beyond the ball radius. The line-error floor is 0.15 m. | [landing geometry](geometry.py), [flight line calls](point_outcome/evidence.py) |
| `boundary_spanned` | The landing-position interval intersects more than one bin. | Lane edges ± one sixth of court width. Depth edges 0, 2 and 4 m. | [landing bins](geometry.py) |
| `contact_zone_boundary_spanned`, `contact_zone_window_incomplete`, `contact_zone_not_generated` | Contact uncertainty crosses a zone edge, or the required position/window evidence is absent. | Edges at ±1 m around the service line and baseline in absolute Y. One supported zone is required. | [contact_zone](shot_analysis.py), [geometry](geometry.py), [bin projection](facts/observations.py) |
| `trajectory_coverage_gap`, `trajectory_missing_3d`, `trajectory_insufficient_samples` | A flight fit has a coverage gap, lacks measured 3D, or cannot form a local fit. | At least three measured samples per side in the local ≈0.10 s flight spans. | [localize_event](../../utils/physics/ball/localization.py) |
| `trajectory_residual_too_large`, `trajectory_flights_disagree` | The fitted flight diverges from measured samples or from the adjacent flight. | Max sample residual 0.30 m. Max disagreement 0.35 m. | [localize_event](../../utils/physics/ball/localization.py) |
| `trajectory_direct_observation_gap` | A refinement window contains a frame without direct ball observations while other candidate checks pass or leave the type unconfirmed. The retained window records why the refinement lacks support. | Every frame in the guarded window needs direct support when per-frame direct observations are available. | [refine_contacts](contact_refinement.py) |
| `trajectory_time_unresolved`, `trajectory_ground_contact_unresolved` | The event time or ground contact lacks support in the two fitted flights. | Time sigma ≤0.070 s and normalized velocity change ≥3. Ground height error ≤0.20 m and descent followed by ascent. | [localize_event](../../utils/physics/ball/localization.py) |
| `player_not_observed`, `body_position_invalid`, `identity_map_unresolved`, `player_identity_unresolved`, `duplicate_player_identity`, `pair_assignment_unresolved`, `pair_side_unresolved`, `conflicting_pair_sides`, `court_end_unresolved`, `player_zone_unobserved` | The position sample lacks a valid player, a single identity map covering the frame, an identity, a pair, the pair's A/B team or a court end. | Valid 3D observation and unique identity, pair, team and court end required. | [position sampling](positioning.py), [position facts](facts/spatial.py) |
| `four_player_slots_unavailable`, `conflicting_team_ends` | The scene lacks four player tracks, or the pairs at the contact frame place one team at both ends or both teams at the same end. | Exactly four player tracks, and the two teams at opposite ends. | [position sampling](positioning.py), [position facts](facts/spatial.py) |
| `event_timing_uncertainty_missing`, `timing_window_outside_clip`, `timing_window_position_missing`, `timing_window_crosses_zone`, `timing_window_crosses_identity_or_pair` | The position zone changes or loses coverage within the contact window. | The whole frame ± saved uncertainty interval must cover the same identity, pair and zone. Zone edges are the service line and baseline. | [position sampling](positioning.py) |
| `near_line`, `uncertain_landing`, `out_direction_uncertain` | Clip rule line evidence cannot distinguish in/fault, or out is established but its direction varies. | 0.15 m line guard, plus the rule's persisted mode-specific clearance where applicable. Direction must agree across supported calls. | [line evidence](point_outcome/evidence.py), [whole-clip inference](point_outcome/whole_clip.py) |
| `flight_gap_contact_possible`, `flight_gap_missing_measured_anchors`, `flight_gap_boundary_uncertain` | Missing frames may contain a contact or boundary crossing, or lack measured endpoints. | Bounded flights use the saved 0.12 m measurement error and 800 m/s² residual acceleration bound for soft tennis. | [flight bounds](point_outcome/flight_bounds.py), [flight evidence](point_outcome/evidence.py) |
| `no_live_contact`, `no_decisive_contact`, `uncertain_contact`, `unknown_contact`, `second_bounce_side_unresolved`, `net_stop_unobserved` | The clip lacks a supported termination, or an uncertain/unknown contact blocks the inference. | Supported contacts and an ordered terminal event or an observed unreturned tail are required. | [point rules](point_outcome/rules.py), [flight evidence](point_outcome/evidence.py) |
| `same_side_or_unresolved_consecutive_contacts`, `intercepted_before_bounce`, `self_court_bounce` | Consecutive shots cannot be interpreted as opposing contacts or an expected landing cannot be verified. | Rally contacts alternate ends. A landing or a supported reply is required for the applicable rule. | [point rules](point_outcome/rules.py), [landing event](geometry.py) |
| `service_fault_followed_by_return`, `terminal_landing_followed_by_contact`, `net_fault_followed_by_contact`, `legal_serve_followed_by_serve`, `multiple_points_or_server_conflict` | Later contacts disagree with the purported ending, replay or server under the point constraints. | A single consistent ending and same server across a replay. Clip policy determines whether separate points are possible. | [point rules](point_outcome/rules.py), [whole-clip inference](point_outcome/whole_clip.py) |
| `serve_restart_tracking_gap`, `serve_restart_unknown_contact`, `serve_restart_unresolved` | A fault/let or ambiguous attempt is followed by an unsupported replay. | Ordered contact windows and covered retry, or the explicitly supported same-side/same-player replay conditions. Auto retry gap ≥0.85 s. | [restart rules](point_outcome/rules.py), [whole-clip restart](point_outcome/whole_clip.py) |
| `point_start_unresolved`, `serve_not_observed`, `serve_contact_uncertain`, `serve_attempt_number_unknown`, `rule_serve_within_clip_lead_in`, `service_lead_in_unobserved` | Opening is missing, supported too weakly, or too early to establish the attempt number. | Supported serve and a 0.5 s lead-in when the opening is unobserved. | [point rules](point_outcome/rules.py), [serve number evidence](point_outcome/rule_evidence.py) |
| `first_fault_without_second_serve`, `service_let_without_replay`, `serve_volley_net_contact_unresolved` | The first fault or let lacks a required retry or a serve-volley sequence cannot establish a net contact. | Second serve after a first fault, replay after a let, and corroborating net evidence for a net call. | [point rules](point_outcome/rules.py) |
| `serve_result_unknown`, `serve_result_unobserved`, `service_contacts_uncorroborated`, `replay_call_unobserved`, `replay_service_line_unconfirmed` | Observed serve or replay lacks decisive rule evidence of its result. | A supported service call needs flight, contact and landing evidence where applicable. | [point rules](point_outcome/rules.py), [whole-clip inference](point_outcome/whole_clip.py), [serve facts](facts/serves.py) |
| `point_correspondence_unresolved`, `point_opening_unobserved`, `point_or_value_unobserved`, `multiple_candidates`, `one_point_per_clip_infeasible` | The sequence lacks a unique point, a fully known value or a legal path, or viable paths disagree. | A common point and one non-missing value over all feasible edges. | [series facts](point_outcome/sequence/projection.py) |
| `score_before_unresolved`, `score_after_unresolved`, `score_uncertainty_propagated`, `score_chain_interrupted`, `initial_or_transition_unconfirmed` | The saved score is open or an earlier score state carries through a locally decided point. | The same score on every feasible transition. The Auto prefix stops at a blocked transition. | [Auto score candidates](point_outcome/score_candidates.py), [series evidence](facts/point_origins.py) |
| `initial_service_order_unknown`, `initial_court_side_unavailable`, `score_server_conflict`, `score_court_end_conflict`, `point_after_match_end`, `score_candidate_limit_exceeded`, `excluded_split_gap`, `overlapping_clip_point_identity_unresolved` | Auto has missing opening state, incompatible observations, a discontinuity or too many states. | Legal connected states, known opening settings, and at most 1,024 score candidates. | [Auto score evidence](point_outcome/auto_score.py), [score candidates](point_outcome/score_candidates.py) |
| `prior_serve_result_unresolved`, `prior_serve_number_unresolved`, `conflicting_prior_serve_evidence`, `overlapping_serve_evidence_conflict`, `ambiguous_serve_time_match` | Earlier attempts block numbering, overlapping observations disagree, or their times cannot separate the physical attempts. | The prior number, result and replay evidence must give one valid continuation in canonical attempt order. Every pair of merged views must agree in time within half a frame of each view. | [serve facts](facts/serves.py), [serve merge](identity/serve_merge.py) |
| `serve_not_certain`, `outcome_not_annotated`, `outcome_gap_or_uncertain`, `legal_serve_not_established` | In a GT or Hybrid ingest, the serve annotation is uncertain, no event settles its result, the settling event is uncertain or follows a coverage gap, or that event does not establish a legal serve. | A certain serve with continuous coverage to a certain net fault, let, or opponent return after one certain bounce. | [serve derivation](identity/serves.py) |
| `serve_after_live_play`, `contradictory_serve_sequence`, `serve_conflicts_with_confirmed_point`, `serve_restart_interrupted` | In a GT or Hybrid ingest, a serve follows live play, the attempts admit no single numbering or serving end, they contradict the confirmed point, or other events interrupt the restart. | One attempt order that is consistent with every result, the serving end and the confirmed point. | [serve derivation](identity/serves.py) |
| `rejected_service_observation`, `contact_time_order_unresolved` | The selected path calls the serve differently from its observation or rejects its observed return, or the contact times overlap so that their order is open. | The observed call and return agree with the path, and the contact times have one order. | [sequence hypotheses](point_outcome/sequence/hypotheses.py) |
| `serve_number_unknown`, `serve_number_unresolved`, `result_unresolved`, `geometry_first_serve_conflicts_with_confirmed_second` | The serve fact lacks a saved value, or a geometry-in prediction conflicts with a confirmed second attempt. | A known number or result and consistency with the confirmed attempts. | [serve facts](facts/serves.py), [serve number evidence](point_outcome/rule_evidence.py) |
| `gt_serve_number_unresolved`, `gt_serve_result_unobserved`, `terminal_gt_visual_serve_result_unknown` | Human review cannot verify a serve number or its result. | A known number or independent result basis, according to the requested fact. | [GT serve facts](facts/serves.py) |
| `terminal_gt_serve_observations_missing`, `terminal_gt_serve_evidence_unresolved`, `terminal_gt_serve_contact_missing`, `terminal_gt_serve_evidence_conflict`, `reviewed_serve_result_unknown` | The composed serve review lacks a cited observation, contradicts the evidence or records an unknown result. | A matching contact and one supported serve result. | [serve evidence](outcome_gt/serve_evidence.py) |
| `confirmed_winner_unavailable`, `outcome_gt_winner_end_unavailable` | The human label names no winning team, or lacks the winner's court end needed to accept its cause. | A labeled winning team. A cause also requires the winner's court end. | [GT facts](facts/outcomes.py), [review binding](sequence_outcomes.py) |
| `outcome_gt_terminal_winner_conflict`, `outcome_gt_winner_end_conflict`, `sequence_terminal_cause_conflict` | The reviewed ending contradicts the labeled winner, the winner's court end contradicts the score ledger or the sequence, or the reviewed cause differs from the sequence's confirmed cause. | The labeled winner is consistent with the ending, every known winner end agrees, and a known cause equals the sequence's confirmed cause. | [review binding](sequence_outcomes.py) |
| `human_review_conflict`, `outcome_gt_winner_conflict`, `gt_terminal_cause_undetermined`, `terminal_cause_other`, `terminal_cause_unknown` | Review disagrees, leaves the cause undetermined, or records a non-countable cause. | Consistent winner and a supported cause for the selected GT scope. | [review binding](sequence_outcomes.py), [GT facts](facts/outcomes.py) |
| `sequence_point_missing`, `sequence_point_ambiguous` | The clip has no saved sequence point, or more than one, for the human label. | Exactly one sequence point in the clip. | [review binding](sequence_outcomes.py) |
| `sequence_point_unresolved`, `sequence_opening_end_unresolved`, `sequence_opening_contact_mismatch`, `confirmed_score_unavailable`, `outcome_gt_score_mismatch`, `sequence_score_conflict` | Human review cannot bind to the saved sequence point, opening or score. | Unique bound point, matching opening and consistent confirmed fields. | [review binding](sequence_outcomes.py) |
| `server_team_unresolved`, `server_pair_unresolved`, `server_player_unresolved`, `winner_team_unresolved`, `winner_pair_unresolved`, `terminal_cause_unresolved` | A historical point or sequence field is missing without a more specific hold. | A known resolved value is required. | [point facts](facts/outcomes.py) |
| `outcome_dependent_confirmation` | The reply supports a legal-shot prediction under continued play. | A supported reply provides a prediction. Confirmation requires an independent outcome route. | [shot outcome facts](facts/shot_outcomes.py) |
| `local_outcome_unobserved` | A saved sequence/score record has no clip-local outcome to cite. | At least one saved local outcome is required to trace a clip-rule cause. | [point evidence](facts/point_origins.py) |
| `no_point_segment_detected`, `point_inference_requires_rule_stream`, `point_missing` | A clip cannot contribute a point to Auto scoring. | The observed timeline needs an inferred point from a supported rule stream. | [Auto ingest](ingest/auto_store.py), [score candidates](point_outcome/score_candidates.py) |
| `service_and_terminal_conflict`, `unobserved_point_in_gap` | These appear in `upstream_reason_codes`. The serve attempts contradict the local ending, or a point lies in an unobserved gap. | A local ending that agrees with the serve attempts, inside observed coverage. | [sequence hypotheses](point_outcome/sequence/hypotheses.py) |
| `trajectory_timing_comparison_unavailable` | Stored geometry lacks the raw comparisons for a timing fit rejection. | Re-extract annotated geometry or prepare a new Auto ingest to save the comparisons. | [hold origins](facts/hold_origins.py) |
| `source_evidence_unavailable`, `unsupported_hold_source` | The ledger lacks the source row or an explanation for the recorded source. | Evidence must be available through a known held-fact projection. | [hold origins](facts/hold_origins.py) |
| `unadopted_annotation`, `outside_point`, `not_a_point`, `landing_not_applicable`, `bounce_outside_point`, `let_after_bounce`, `net_stopped`, `service_let` | The observation is outside the relevant fact population. | In-point, supported contacts and an applicable point or landing. | [contact and landing facts](facts/observations.py), [point facts](facts/outcomes.py) |

#### Build statistics from a published match

Use Docker with PostgreSQL 17 and the repository Python environment. Point the builder at a
match with `manifest.json` and `SHA256SUMS`, and place the analytics output outside it.
Use the Alembic, SQLAlchemy and psycopg versions in `uv.lock`. If the shared virtual environment
lacks them, install the pinned versions with `uv pip install --target` and add that directory to
`PYTHONPATH`.

```bash
.venv/bin/python -m src.tennis_scene.analytics match-build run "$MATCH_DIRECTORY" \
  --output "$STATISTICS_ROOT" --database cleanup --strict
```

The command builds the ingest audit, annotated sequence, hitters, geometry, player identities
and stored point outcomes. The default `reviewed_sequence` mode uses high-confidence sources
`human_reviewed` and `human_corrected`. When published clips still need review, the command
prints the local URL and waits before starting the dedicated database. Save the pending clips
in the browser to continue through statistics in the same invocation. The review instructions
include the port and the restart behavior. [Point outcome review](../human_annotation/README.md#ポイント終了原因の確認)

Review mode reports an input wait if the human score chain breaks, including after selecting
nonconsecutive clips. The ingest audit
identifies the clip. Confirm the intervening points and the score and server order in
Human Annotation, then publish the corrected inputs and use a new statistics output.
For explicitly annotation-only statistics, pass `--mode annotated_sequence`. With a strict
or supplied policy, it uses the observed sequence and records annotation and inference
provenance. A score-chain wait remains visible in the ingest audit.

Choose one reading explicitly with `--strict`, `--best-estimate`, `--fact-policy FILE` for a policy audited
for the selected mode and release, or `--derive-fact-policy` to audit and derive it in the same
run. Derivation needs train clips with independent comparisons and the evaluation identity
and visual hitter references. A missing choice or missing evaluation evidence returns an
input wait with the available ways to proceed. A change to the evaluated match release uses a
new output directory.

Each mode has its own directory under `STATISTICS_ROOT`. It contains `progress.json`,
`statistics.json`, the ingest audit, per-stage receipts and `database.json`. The command
returns 3 on an input wait. Rerun it to resume. The ingest audit can be reused, and the DB
stages are rebuilt in a new dedicated instance after cleanup. A completed result pins its
review, policy and receipt checksums and is reused on an identical rerun.

`--database cleanup` removes the dedicated container and volume. Use `--database keep` to keep
the dedicated DB after successful generation, for example for
[Web deployment](../../tennis_web/deployment/README.md#開発用-postgresql-17). The receipt
identifies its loopback port and owned resources. Input waits and failed builds clean up their
provisional database.

##### Best estimates and hold counts

The statistics reading is independent of the sequence mode. Keep the same published
match and output root for both builds. Each command owns a separate database.

```bash
analytics=(.venv/bin/python -m src.tennis_scene.analytics)
build=(match-build run "$MATCH_DIRECTORY" --mode annotated_sequence --output "$STATISTICS_ROOT" --database cleanup)
"${analytics[@]}" "${build[@]}" --strict
"${analytics[@]}" "${build[@]}" --best-estimate
"${analytics[@]}" metrics compare-holds \
  "$STATISTICS_ROOT/annotated_sequence/statistics.json" \
  "$STATISTICS_ROOT/annotated_sequence_best_estimate/statistics.json"
```

`compare-holds` reads the two reports offline. It checks the match and sequence pins
and returns `cell_count`, `by_status`, `held_cell_count` and `by_reason` with
`strict` and `best_estimate` columns. A cell contributes once per distinct key in
`unknown_by_reason` and once to the held total if any key is present. An empty
population with no unknowns contributes only to the total and status counts.

For a single PostgreSQL instance run `metrics generate` twice with the same match and
manifest arguments, adding `--best-estimate` only on the second invocation. Save stdout
to distinct files. The default reading is strict. A train-derived fact policy and
`--best-estimate` are mutually exclusive. A best-estimate policy sets
`input_policy.best_estimate=true` in the generation fingerprint and in every snapshot's
filters. Use `snapshot_policy(filters).estimation_mode` to read the selection, including
older strict snapshots. The JSON report also names `estimation_mode`. Both generations
remain available to `metrics evidence`. For older statistics through v20, regenerate
the required readings and use the new v21 IDs for evidence and the Web reader.
Regenerate reviewed best estimates made before the server-conflict and out-subtype
evidence fixes. Only their estimation fingerprint changes.
Best estimates of any mode made before missing speeds came from the outgoing flight
also use contacts from `s4_geometry.v5` or older. Renew the geometry first, because
`metrics generate` alone would combine the old contacts with the new speed rule. Rerun
`geometry` on an annotated ingest or reingest the Auto observations. For a reviewed
sequence, rerun `positioning` and `shot-pose` next, since both pin the geometry. Then
generate both readings.
Best estimates made before the practical miss rates counted net errors only need
`metrics generate --best-estimate` again.
Republish the Web summary after regeneration.

The best-estimate rules apply when binding statistics. The published annotations and
the evidence rows stay intact.

- Count adopted probable and uncertain in-point shots. Serve analysis admits probable
  serves. For point contact coverage, ignore annotation gaps and admit probable and
  uncertain labeled contacts. Truncation and unknown event kinds still require
  evidence.
- Ingest stores half-open `inactive_ball_intervals` from the published scene when
  every camera reports `no_active_ball`. Best estimates treat those frames as outside
  play with no contact, including in the serve options used for sequence rates.
  Unknown positions, missing 3D samples and single-camera disagreement cannot
  establish inactivity. An empty list means no intervals were found. If this
  field is absent, best estimates require a new ingest. GT and Hybrid use
  ingest definition `7`. Sequence ingestion pins the per-clip intervals in
  `inactive_ball_intervals_sha256`. Rerun ingest on the same release and use the
  returned match context for the evidence stages and statistics, or run
  `match-build` in a fresh output directory. The older context remains intact.
- Use the available S4 call for a missing landing decision. Serve conditions use the match sequence's server,
  winner and pre-point score when human scores are unavailable. Forced and unforced error
  metrics exclude points without a reviewed assessment.
- Resolve contact zones, height bins, landing lanes, depths and sides at the
  centre of the position interval. X equal to zero belongs to the positive side
  in hitter coordinates. Judge the ball disk at the centre position using the
  same court and service box. Use the centre for serve thirds and project an
  outside landing to the nearest point in the diagonal half for course only.
  A net stop excludes the shot from landing metrics, including serve course.
- Use the best rejected paired fit when its residual is too large or its two
  flights miss each other. Use the annotated frame
  for unresolved timing and the annotated bounce at ball radius for unresolved
  ground contact. At a coverage cut, fit across the cut with the original 3D
  validity mask, then interpolate if that fit fails. Interpolate missing heights
  and unassigned height bins between the bracketing observations. Take a missing
  speed from the outgoing flight of the rejected fit or of the fit across the cut.
  Without either, divide the 3D displacement between the bracketing observations
  by the elapsed time.
- Follow annotation order when timing windows overlap. Interpolate only missing
  3D positions. Keep the measured bounce centre when a gap occurred earlier in
  flight. Record a position interpolation separately from the chosen annotation
  time or order. A bounce in an inactive interval remains outside play.
  A coverage cut can hide a net stop or
  a return before the bounce. Recheck the annotated flight end before assigning
  a landing. For a truncated flight, extrapolate from the last two observations
  of the final flight arc, after any net touch. Use constant horizontal velocity
  and gravity of 9.81 m/s² until the ball centre reaches the radius. Keep the
  hold if the samples lack point attribution or no future ground crossing exists.
- Count every shot with a known result in the practical values of the shot error rates.
  The next contact shows a legal shot. It counts from the same side too, because the
  annotation can lack the opponent's contact. It shows nothing if the review names the
  earlier shot as the one that lost the point. It also shows nothing if S4 saw the ball
  stop in the net or bounce on the hitter's court and the contact is on that side.
  A net stop, an own-court bounce or a reviewed miss shows a miss. A point that ended
  unreturned shows that its last shot was legal. A ball in the net never lands, so line
  calls alone would leave net errors out of every rate. How often these routes find a
  result depends on the result itself, so the value of the cell still excludes them and
  gives a range. The practical estimate reports them as `unverified_estimate`, like a
  reading with a fact policy.
  One bias remains and lowers these rates. If the ending of a point is unresolved, its
  earlier shots count as legal, but the last shot, which is often the miss, stays unknown.
  Read `unknown_count` with the rate.
- For a held hitter, use the highest scored S2 candidate, including a root-only
  observation. Resolve the global ID from the nearest identified interval of the
  same track in the clip. Use the closest stable roster containing that player
  for a missing or short interval. A point without a complete pair assignment
  borrows the nearest complete point's pair keys. Ties favor the earlier observation.
- Without a confirmed scoring anchor, the pair serving first in match time is
  team A and the opposing pair is B. An adopted in-play serve remains the
  opening even if its sequence point is held. If its pair cannot be identified,
  later serves cannot establish this anchor. The assignment follows the pair through
  end changes and can disagree with the order in `match.json`. This mapping
  supplies team credit for shots and points. Unreturned shots use the hitter
  of the credited contact.
- A missing server uses the hitter at the serve. For a missing receiver, require
  an identified opponent across both the net and the center line from the server.
  Prefer the confirmed server over a conflicting hitter when the observed
  serve end supports that server. The identity writer saves valid court-plane root positions at
  serve frames in `player_identity_maps.evidence_json.serve_root_xy_m`.
  Rerun `identity` on earlier annotated ingests to add these observations.
  Adding positions alone preserves the map and pair IDs, strict generations
  and positioning fingerprints. For Auto, rerun `ingest --mode auto` with the
  original inputs and settings and use the new v5 ingest context. It samples
  positions using the shot linked to each inferred serve attempt. A regular
  game with no consistent serving player uses the server of its opening point.
  Missing observations leave their holds in place.

S4 stores the extra samples and fit candidates for these rules in
`quality_json.estimation_support` on affected rows. Rerun geometry on the same
pinned input to add missing evidence to existing rows, then regenerate best estimates.
Adding this field alone preserves strict snapshot IDs and the positioning input hash.
The [geometry reader](statistics_geometry.py) applies substitutions to private
copies for the best-estimate cells. An interpolated or extrapolated landing
retains its estimated source. Overlapping views keep the original contact measurements
even if another view supplies the landing. A conflict retains the estimates used
by the competing views. The saved S4 decisions and strict criteria stay intact.

**Reviewed sequence.** In `reviewed_sequence` the ledger supplies the winner
and score. [Review constraints](statistics_reviewed.py) use the original label
even when its source or confidence prevents admission. Only a point with a
successful sequence binding can use the following estimates.

- Fill missing bounds at the first and last eligible, adopted in-point events.
  Leave them open if the interval would omit the label's deciding contact,
  terminal event or terminal frame. Keep excluded shots after the end in the
  contact audit without creating another point. An estimated end cannot
  establish full contact coverage for the ace-rate denominator.
- Number serves in contact order, skipping lets. A first attempt needs more
  than half a second of lead-in. For `second_serve_after_fault`, require the
  same identified server and a fault on the immediately preceding non-let
  delivery of this point. A confirmed sequence server must agree with both
  hitters. This can also establish the number independently
  when the review supplies a result without numbering the serve. Respect
  any GT number. Use the service-box call or the first adopted bounce after
  an excluded one. A later serve (including a let) or a double-fault label
  rules out an in call. Do not estimate a serve after the deciding contact.
  A number inferred after omitting an inactive serve cites its interval.
  Preserve a human `unknown` and reject results contrary to any GT attempt.
  A known result must agree before using the adopted bounce for course.
- Use contact order for roles through the deciding contact. A serve ace
  precludes an estimated reply even without a deciding contact ID.
  A return requires an in serve. A following contact supports continuation.
  A net stop, own-court bounce or opponent-half call can establish a result consistent with the
  ending. An inactive deciding contact or undetermined label blocks these
  shot decisions. For an unadmitted ending the final result requires agreement
  between S4, the original label and the confirmed sequence cause.
- If S4 and an admitted high-confidence human label both say out but
  disagree on its subtype, use the reviewed subtype for the shot miss rates.
  `prefer_reviewed_out_subtype` records both calls and the conflict on the
  label. The geometric landing keeps the S4 call.
- A confirmed sequence cause can fill an AI draft. For a low-confidence human
  review it must also agree with the review. Apply this after checking admitted
  labels and retain all binding conflicts. Credit the last legal contact only
  to the winning team. A missing individual loss on an error requires the
  final eligible hitter to belong to the losing team. An `other` ending
  also requires evidence of a failed shot by that player.
  For a winning return or rally shot in doubles, exclude the point from
  individual losses with `unreturned_doubles_rally`. Retain the team result
  and keep the receiver attribution for a service ace.
- Start the rally at the last legal serve and use resolved outcomes for
  returns and completed shots. Estimated return roles and rally counts cite
  the GT that supplied the legal serve. Receiver assignments that depend on
  an estimated in call carry its evidence. The annotated path's ace,
  double-fault and ending estimates do not run here.

Both readings compare sequence fault causes in the [stored GT vocabulary](outcome_gt/vocabulary.py).
The serve overlay preserves the original observation for inspection.

**Annotated sequence.**

For `annotated_sequence`, [path selection](statistics_path.py) uses a single
complete path with the fewest rejected observations. At each step, ties on
that support use the lowest option index, then the before state, after state
and stop layer. The point, service, score and game populations use that same
path. Adopted contacts can join a point through the option's source event IDs.
Missing interval endpoints use the first and last in-point annotations.
An excluded annotation outside the selected points stays in the contact audit.

[Play estimates](statistics_play.py) use contact order for shot roles and
continuations. For a last shot, use the geometric line call when available.
A subsequent contact by the opposing side takes precedence over a conflicting
geometric out call. Count that shot as in for error rates, and exclude it
from metrics conditioned on landing lane, depth or course. The estimated
decision and the original geometry evidence remain available for inspection.
The reply supplies no confirmed landing call or position on the point diagram.
A net stop counts as `net_error` and an own-court bounce counts as `other`.
Both count as failures in shot rates and have no applicable opponent landing.
The shot ledger and analysis rows retain the generic miss for the overall
rate. Only the four named net and out subtypes have separate rates.
Rally counts include the terminal error contact and completed shots exclude it.
The return and completed-shot counts use the last shot's result or a supported
terminal hypothesis. Without either, the affected counts stay unresolved.
Unresolved shot credit uses the last annotated contact. Assign an unresolved
player loss to that hitter only when the hitter belongs to the losing team.

Serve attempts use their order, skipping lets. Service-box geometry supplies
missing results. When the opponent returns a serve that geometry calls out,
use the return to resolve the serve as in before evaluating double faults
and service rates. Exclude its disputed landing from serve course. The existing
numbering requirements for conditional error rates still apply.
If an excluded bounce interrupted the flight, the first
adopted in-point bounce before the next shot supplies the position for the
service-box call and the serve course. Bounces in inactive intervals are skipped.
Sequence ingest records valid release-frame observations under
`clips.metadata_json.adopted_bounce_positions`. Rerunning ingest on the same
pinned release adds these samples to older clips. Only the best-estimate
fingerprint includes them. The S4 rows stay intact.
When a legal attempt is unclear, the last serve can start the return and
rally populations without supplying a service-box decision. An absent return
contact implies an ace unless the point ended in a double fault.

For [missing terminal causes](statistics_endings.py), a second service fault
establishes a double fault. Otherwise use the highest-weight local hypothesis
that agrees with the selected winner and cites only active observations. Otherwise credit an
unreturned shot if the winning side hit last. A losing side's last shot uses
its out direction, a net stop, or `other`. With no last contact, use the most
frequent resolved cause from the same match grouped by whether the server won.
Ties follow match order and an empty group leaves the cause unresolved.
The rate confirmation policies govern which inferred outcomes contribute to
bounds. Regenerate earlier best-estimate snapshots in a fresh output directory.

To add a rule, check `input_policy.best_estimate` (or `data.best_estimate` after
binding). Attach each substituted field to the [Sample](statistics_samples.py) that uses it
with [EstimatedInput](statistics_estimates.py). For example, a resolved line call
can carry the following evidence.

```python
from src.tennis_scene.analytics.statistics_estimates import EstimatedInput

sample = sample.with_estimates(EstimatedInput(
    table="shot_geometry_features", row_id=geometry_id, field="landing_result",
    reason="landing_line_call_unknown", rule="use_observed_geometry", value="out_wide",
))
```

Keep the hold when a rule cannot supply a value. Carry the input through dependent
samples, including decisions about population membership. For instance, a
probable shot can establish the next shot's role or the previous shot's result.
A sequence score can rule a serve out of a conditional population. Both kinds
of dependency must retain the fields used in that decision. The cell builder stores
`estimated_inputs` and `estimated_input_count` in `filters.confirmation_evidence`.
It counts each `(table, row_id, field)` once and rejects conflicting records and
estimated inputs on strict cells. Strict cells have count zero. The existing
`practical_estimate.estimated_count` counts samples in the separate practical reading.

#### Audit the fact ledger

Run against a match with a pinned reconstruction. `DATABASE_URL` selects the target scope. For a separate GT match, pass `--reference-match-context`; set `FACTS_REFERENCE_DATABASE_URL` when its scope lives in a different database. Auto requires known clip boundaries and a separate GT scope on the same clip timeline. The GT scope needs the stored reviewed outcome reference. Its annotated contact, score and identity records remain independently addressable. An annotated sequence can also use its own stored contact annotations, reviewed outcomes and the independent identity intervals under `evaluation/`.

```bash
.venv/bin/python -m src.tennis_scene.analytics facts audit --match-context "$MATCH" --owner-team "$OWNER" \
  --reference-match-context "$GT_MATCH" --match-directory "$match" --manifest-sha256 "$MANIFEST_SHA256" \
  --terminal-gt-sha256 "$GT_SHA256" --hitter-reference "$HITTER_CSV" --hitter-reference-sha256 "$HITTER_SHA256" \
  --scenes-output scenes.json > audit.json
```

The JSON records the input pins, explicit reference mapping by fact kind, and counts by kind, decision, reason and split. `reference_available` counts independent references. The held prediction numerator is `held_prediction_correct`, and `held_prediction_evaluated` counts cases with both a prediction and independent reference. `held_without_prediction_with_reference` measures the remaining coverage gap. Confirmed values use `confirmed_correct`, `confirmed_wrong` and `confirmed_evaluated`. Missing, same-source and unresolved references have separate counters. Train and val have scores by default. Test entries have counts.

- Score counts use one independently referenced record for each match, fact kind and physical subject. Representative selection uses split order (train, val, test), decision (confirmed first), availability of a value, then clip and record ID. `duplicate_score_records` counts the remaining independent records. `duplicate_clip_records` counts raw rows outside the first clip of each physical subject and is available for count-only splits.
- Annotated contacts join by original event ID for annotated streams and by one-to-one proximity within two frames for Auto. Hits use the pinned visual labels. Identity and pair intervals compare all covered annotation segments. Anonymous player IDs without an unambiguous train assignment are unresolved. Point winners, servers and scores use the confirmed Human Annotation ledger in the sequence's team order when applicable. Sequence point references require a unique opening-contact match.
- Serve facts use bound GT attempt numbers and results with observed evidence. Terminal cause uses selected reviewed outcome labels, by default high-confidence `human_reviewed,human_corrected`. The provenance checks recognize winners validated against the same score ledger and serve results supported by the same annotated return. References with an unknown value, an unverified provenance link, conflicting values or a pending human review are unresolved. Landing calls compare binary in/out from the four `outcome-gt line-calls` reference categories and retain the original labels in the scene evidence.
- The QA exclusion audit uses the [video question planner](../../tasks/event_vlm/db_qa/README.md) on the selected teacher reading, or on confirmed facts when no policy is supplied. It summarizes the planner's train and val exclusions by fact ID.
- `held_origin_groups` reports counts and held-prediction accuracy by upstream code, fact kind and split. One hold can contribute to multiple causes. Comparisons deduplicate the same physical fact within each cause. Test has counts only. `hold_origin_coverage` reports the number of held records with an origin and counts for each missing-origin code.
- Each root has a `downstream_unblocked` count for records with that sole root and a `downstream_reachable` count that also includes records with additional blocking roots. These counts follow the ledger's blocking edges.
- `--scenes-output` writes held facts and independently incorrect confirmed facts by ledger ID. `records[id]` gives the clip, times and half-open frame window. `clips[clip_id]` gives the shared ball and player XYZ arrays in court metres, event frames and DATA_ROOT-relative video paths at the clip frame origin. Invalid coordinates are `null`. Each held scene carries its origin or missing-origin code. A scene's `score_sequence_point_id` links to `score_sequence_points`, whose entries give the saved score-before, score-after and winner states and link to adjacent points within the same series. The `previous_point_ids` and `next_point_ids` lists include each hypothesis for the adjacent point. The singular links are set for a unique neighbor. Exclusive starts within a one-point-per-clip sequence share a slot and link through `alternative_point_ids`. An Auto clip without a point has a `clips/<id>` entry with the saved reason in the same index. Scoring fields are absent from count-only split scenes. Both output hashes cover the exact UTF-8 bytes, including the newline.


Run [prepare_match_analytics.sh](../../../scripts/prepare_match_analytics.sh) from the repository root with the match directory, the Auto scoring settings JSON, and its SHA-256. Set `OUT`, a new `TENNIS_WEB_DB_CONTAINER` name and its `TENNIS_WEB_DB_OWNER` label. The script builds the reviewed sequence from the match store and prepares Auto and independent GT scopes in a separate database. It records the loopback port and database scopes under `OUT` and leaves the container available for comparisons.
The script saves the pinned Auto settings bytes under `OUT` and verifies their SHA-256 when ingest reads them.

Add `--complete` to derive the train-based policy for `reviewed_sequence`, `annotated_sequence` and `auto` and export their ledgers, readings, audit scenes, statistics and train/val QA. Use a new directory for `OUT` on each complete run. Receipts record the input hashes, commands and elapsed time. `outputs.sha256` is written after all stages succeed.

```bash
bash scripts/prepare_match_analytics.sh "$MATCH_DIRECTORY" "$AUTO_SETTINGS" "$AUTO_SETTINGS_SHA256" --complete
```

#### Freeze a hold policy and read facts

`held_prediction_groups` groups held records by fact kind, hold reason and prediction source kind. It counts independent comparisons once per physical fact within each group, with train taking precedence across split copies. Run the audit and derive a policy separately for each input configuration. An annotated sequence uses `annotated_sequence` as its input mode even when the audit includes the reviewed score binding.

```bash
.venv/bin/python -m src.tennis_scene.analytics facts policy derive --audit audit.json --output policy.json \
  --relax-min-accuracy 0.90 --reject-below-accuracy 0.70 --min-comparisons 10
.venv/bin/python -m src.tennis_scene.analytics facts read --match-context "$MATCH" --owner-team "$OWNER" \
  --mode teacher --policy policy.json > teacher.json
```

Derivation uses the train split. A measured group with at least ten comparisons is `relax` at 90% accuracy or higher and `reject` below 70%. Other measured groups are `estimate`, including groups with fewer than ten comparisons. Groups without an independent comparison remain held and have a null policy decision. The policy records the exact audit SHA-256, input pins, thresholds and train counts. The same audit bytes and thresholds yield identical policy bytes. Readers require matching ingest provenance, including the identity condition and derived input pin.

| Mode | Records |
| --- | --- |
| `strict` | Confirmed facts. A policy is optional. |
| `teacher` | Confirmed facts and held predictions in `relax` groups. |
| `practical` | Teacher facts, held predictions in `estimate` groups, and predictions in policy groups with zero independent comparisons. |

`facts.readings.read_view` provides the same reading for Python callers. Each admitted record retains its original `decision`, the `adopted_value`, and its `policy` with the policy SHA-256 and adoption basis. The `analytics_fact_reading.v2` bases are `confirmed`, `policy_relax`, `estimate` for measured estimates, and `unverified_estimate` for a prediction in a group with no independent train comparisons. A downstream hold keeps its own judgment and requires its own prediction and an eligible policy group. `diagnostics.unknown_groups` counts held rows whose group did not occur in train.

The ledger supplements some holds from saved evidence. A/B uses consistent sequence server votes under `first_server_a` and two known pairs. The audit builds its A/B reference from score and annotation anchors within each split, translates the score ledger's first-server label into sequence order, and records shared annotation anchors as same-source evidence. GT serve holds require the accepted saved sequence binding and a uniquely linked attempt. A service-box prediction requires a unique service court and agreement across the complete bounce window. A legacy row with only nominal coordinates can support that prediction when its full window is one observed frame.

Repeat `facts audit` with `--policy policy.json --comparison-output comparison.json --scenes-output policy-scenes.json` to check the policy on train and val. Comparison groups give raw adoption counts and independently evaluated and wrong counts by split, fact kind and mode. Independent comparisons use one admitted representative per physical fact per mode. `downstream_with_adopted_blockers` lists the still-held records whose recorded blockers were all admitted in that mode. Each scene record gains a `policy` field with its decision and applicable readings.

#### Score a frozen policy on test once

After approval of the threshold and policy, repeat the same audit with `--policy policy.json --score-test "$POLICY_SHA256"`. Supply the SHA-256 of the exact policy file. The target and reference inputs must match the pins used to derive the policy.
If a policy was frozen before the spatial facts for video QA were added, test scoring uses the earlier fact population only when its recomputed digest matches the policy. The receipt records that population's digest and checks the same scope, reference pins and one-time reservation.

Test scoring requires analytics migration `0015_fact_test_score_receipts` and a connection allowed to write the receipt in the target database. The CLI reserves the benchmark and input mode in `fact_test_score_receipts` before scoring, then saves the policy digest, input pins and test results. The unique database key blocks repeats from other working directories or clients using that database, including a changed policy or an interrupted run. The migration preserves existing receipts on downgrade attempts.

## Attribute annotated shots to local players

After ingest, run the hitter rule for the selected team and run.

```bash
.venv/bin/python -m src.tennis_scene.analytics hitter \
  --match-directory "$match" --ingest-run 1 --owner-team 1
.venv/bin/python -m src.tennis_scene.analytics query shot_hitter_estimates --owner-team 1
```

The writer requires the ingest run to contain the complete clip set for its video in the pinned manifest. It verifies each clip archive, annotation hash, adopted shot including its status, and any recorded event component hash before saving in one transaction. Estimate rows inherit the event's visibility. Running again with the same evidence keeps the existing rows and timestamps. A changed rule version gets its own rows.

The rule scores each player's root and COCO17 wrists over the uncertainty window. It uses three-dimensional ball-to-landmark distance, court-side agreement, observed motion before and after contact, and mask support. Each candidate carries the ball-and-landmark valid frames and the highest-scoring contact sample. The margin compares the two highest measured scores. Near the net, every reachable rival on the opposite or unknown side can trigger abstention. A reachable same-side rival with both wrists missing also triggers abstention when the ball is valid in just one frame of the contact window or its motion on either side of contact is unavailable. `local_player_index` addresses the scene array and `local_player_id` stores the corresponding value in `player_track_ids`. Both fields and the selected landmark are NULL when the rule abstains. The row retains the leading evidence and the reason.

The [rule version and thresholds](hitter.py) are tied to the [visual audit and evaluation](../../../knowledge/runs/run-i2759-v4-hitter-rule-eval/README.md). Update the rule revision when changing the scoring or decision logic.

## Resolve identities, pairs and serve attempts

Run the hitter and geometry writers against the ingest before resolving identities.
Set `ingest_run_id` and `match_context_id` from the ingest response.

```bash
identity_manifest_sha256=$(sha256sum "$match/manifest.json" | cut -d' ' -f1)
scope=(--match-directory "$match" --manifest-sha256 "$identity_manifest_sha256" --ingest-run "$ingest_run_id" --owner-team 1)
analytics=(.venv/bin/python -m src.tennis_scene.analytics)
"${analytics[@]}" hitter "${scope[@]}"
"${analytics[@]}" geometry "${scope[@]}"
"${analytics[@]}" identity "${scope[@]}"
"${analytics[@]}" attributions --ingest-run "$ingest_run_id" --owner-team 1
"${analytics[@]}" metrics generate --manifest-sha256 "$identity_manifest_sha256" \
  --identity-manifest-sha256 "$identity_manifest_sha256" --match-context "$match_context_id" --owner-team 1
```

- Identity verifies the automatic player links selected by the clip completion markers, the identity registry, and each adopted scene or annotated identity interval used by the selected ingest condition.
- `player_identity_maps.local_player_id` is `player_track_id`. The evidence records the P-axis index, identity scope, original sidecar row and interval, source, method, margin kind and input hashes. Bounds are half-open in clip frames. Mixed tracks retain each annotated span and any intervening unassigned spans. Unassigned frame IDs have a NULL global ID.
- `team_pair_assignments` covers the clip with half-open intervals. An observed doubles roster requires two distinct global IDs on each side with valid 3D roots at least 0.35 m from the net for a continuous 0.25 s and at least two frames. The pair key is a compact JSON array of the two global IDs in sorted order. Singles uses one player per side and the player's global ID as the key. Interpret these keys within their identity scope. Court changes preserve the keys.
- `s3_court_pairs.v2` joins a doubles gap of at most 0.25 s between observed stable rosters with the same four identity maps on the same ends. The elapsed time between the bounding frames must be too short for any of the four players to reach the net and return at 12 m/s, using the [player-root speed limit](../pipeline/components/body/reconstruction.py). Each available root in the gap must agree with the roster outside the net deadband. The row records the filled half-open ranges in `evidence_json.bridged_gaps`. The `court_pair` and `scoring_team` facts carry the same ranges in their metadata. Unbridged gaps retain a NULL pair key and their hold reason. Attribution, exports, facts and statistics use the v2 generation for each clip that has it and read v1 for clips still on v1.
- Rerun `identity` on an existing annotated ingest or rerun the pinned Auto ingest to compute v2. For annotated sequence results, rerun `ingest --mode annotated_sequence` and the downstream writers on the resulting scope. The sequence uses the same roster rule for contact windows and pins the assignment version in its inputs.
- The confirmed score's server and a certain annotated serve side at a stable pair interval anchor A/B. The serve must pass the same point-context checks used for attempts. A confirmed clip with competing serve-and-rally sequences holds the anchors and reports the reason. The opening score is checked against `match.first_server` and compatible S2 evidence corroborates the pairing when available. Agreeing anchors propagate to the same pair keys across clips. A non-NULL key with NULL `scoring_team` retains the geometry and records the scoring hold independently. `resolution_status='resolved'` indicates both the scoring team and pair are available.
- Within a `MatchPointId`, match overlapping serve contacts by source time within the combined half-frame sampling tolerance. Each physical attempt can retain number evidence from one clip and result evidence from another. Conflicts are held with their contributing evidence. Manual rows keep their IDs, reviewed values and provenance. Linked reviews can establish a transition, and any additional observed attempts can supply their own rows. Unlinked reviews join only when the available number and replay evidence identifies a unique attempt. An unresolved match to a review holds potential duplicates. The row's point and optional event remain clip-local. `evidence_json.canonical_attempt_index` gives the order across matched clips when the source time is available.
- Derived results use certain annotated service lets and net faults connected to a serve by covered frames. A certain opposing in-point return after one certain bounce establishes a legal serve. A bounce by itself supplies no line call. A confirmed point start or a forced transition through a fault establishes a serve number. A let keeps that number and increments a known replay index within continuous coverage. Confirmed dead-ball events keep the transition. Unclassified contacts and unexplained outcomes interrupt the number and replay evidence. Missing or contradictory evidence preserves NULL numbers or replays and `result='unknown'` where applicable. The report retains points without a usable sequence.

Use `query` to inspect `player_identity_maps`, `team_pair_assignments` or `serve_attempts`. The writer replaces the run's derived evidence in one transaction and retains the IDs and timestamps of unchanged rows on identical retries. `identity --format csv` reports the same match summary and clip diagnostics as JSON.

### Player observations

Run `python -m src.tennis_scene.analytics.player_observations --match-directory "$match"`.
Pass the known `--opening-a-end` and one `--identity` to `generate`.
`match_default` uses the reconstructed automatic links.
For evaluation, `gt_id` uses the identity intervals under `evaluation/`.
The generator writes one JSON document with court-space roots, wrist and ball
observations and contact candidates. It anchors A/B through the stable roster
at the first serve and the supplied opening end.

The document's schema is `tennis_scene.player_observations.v1`. Check its
`dataset_id`, `video_id`, `input_sha256` and scoped `identity` before joining.
Each `points` row uses `(clip_id, point_key)` with `point_key="point"` in
the match clip windows. Join attempts by `(clip_id, source_event_id)`.
`observed_attempt_index` is the zero-based order of annotated serve contacts
within that clip. The source time of an event is `source_start_sec + frame/fps`.

Both levels have the following `observations`.

| Field | Candidate value |
| --- | --- |
| `server_player`, `receiver` | Scoped global player ID. Receiver evidence belongs to the first supported return after a serve. |
| `server_team` | `A` or `B`, using the opening anchor. |
| `serve_end`, `team_a_end`, `team_b_end` | `-1` or `1` for the world Y end. |
| `service_court` | `right` (deuce) or `left` (ad), from the server's view facing the net. |

Each observation contains `status`, `reasons` and `candidates`. A
`resolved` observation has one supported value. An `ambiguous` observation
retains alternatives or a single value with a hold reason. A `missing`
observation has an empty candidate list. Each candidate carries `value`,
`confidence` and a list of keys into the attempt's `evidence`. Resolve
point-level evidence keys across its attempts. Keys shared across fields
identify the same contact or roster. Evidence includes frame indices,
positions in metres, the observed local track and the identity interval.
Intervals are half-open. Confidence is a heuristic weight in [0, 1]. Holds
reduce contact and roster scores. The document
also retains `point_flags`, `identity_issues` and `possible_track_relinks`.
When a relink is suspected, later observations that use the affected IDs are
held, including the team and roster ends. An affected opening roster leaves the
A/B mapping unavailable. A server contact without a valid root holds all four
serve fields. A score-gap competitor contributes its own root and service half,
including when its distance is just beyond the hitter's reach cutoff.

Use `audit` on the saved artifacts to compare them with independently
reviewed player contacts and the C12 replay of the confirmed score ledger.
The audit also checks service-order consistency within each game. See the
[fixed inputs, command and results](../../../knowledge/runs/run-meiji-v6-player-observations/README.md).

### Shot attribution for readers

`analytics.export.export_records()` and scoped CLI export add `shot_attributions` for scopes with S3 evidence. `attributions` reads the same records as a single JSON array or CSV table. Each row represents an adopted shot, with `in_point` retained for downstream eligibility. Use `ball_event_id` to join a shot or serve attempt and `point_id` plus `MatchPointId(match_context_id, match_point_key)` to identify its clip-local and canonical point. For manual attempts without a linked shot, the serving individual remains unknown.

The join uses S2's local player index and track ID at the nominal annotated event frame. It recovers that frame's `player_frame_global_id_index` through the verified identity interval. The result carries the event, source time, hitter estimate, identity map and pair assignment IDs with independent missing reasons for individual, pair and scoring team. Identity map evidence leads back to the exact sidecar row and interval. An identity-only promotion can reuse S2 from the shared annotated event component. A release with rebuilt player inputs requires S2 evidence from the corresponding scene and component. An incompatible estimate receives `hitter_scene_lineage_mismatch`.

## Extract and audit shot geometry

```bash
.venv/bin/python -m src.tennis_scene.analytics geometry --match-directory "$match" > match-geometry.json
.venv/bin/python -m src.tennis_scene.analytics geometry --match-directory "$match" --ingest-run 1 --owner-team 1
.venv/bin/python -m src.tennis_scene.analytics query shot_geometry_features --owner-team 1 --format csv
```

The first command audits all 69 clips without a database. It checks the pinned manifest and scene indexes, the adopted event components, and the checksums of the arrays used by S4. The report gives per-clip and per-split field availability, missing reasons, crossing statuses, landing sources and train/val bin counts. The ball observations are reconstructed clip measurements. The ballistic unit test supplies independent numerical truth.

With both database flags, geometry joins the ingest run by clip and original event ID and uses its point eligibility. For a SceneResult v5 run, supply the same explicit manifest pin used at ingest. Geometry reads the released ball trajectory and observation mask from that scene archive, verifies the event component, and records those SHA-256 values with the release pin in each flight arc and shot feature. Statistics validate those references before using the shot features.

The DB selects an explicit CLI profile or override first, then the registered match profile, then the sport default. The selected profile must match the stored sport. All four geometry tables can be read by `query` and included in a scoped JSON or CSV export. Matching writes retain the same row IDs. Re-extracting with a new profile replaces that clip's shot geometry and crossing rows atomically. The pinned inputs, match registration, and earlier profile records remain available. The report names the selected profile per clip.

Meiji defaults to `soft_tennis_standard` with a flat 1.07 m tape and 0.033 m ball radius. Use `--profile tennis_itf_standard` for a 0.914 m center, a 1.07 m endpoint, and a 0.0335 m radius. Its linear net height and effective span use the existing court geometry over the doubles width. `--profile-overrides FILE` applies JSON parameters to the selected standard or the sport default. Assign a distinct `profile_key` and a `source_kind` of `measured` or `custom`. An optional `source_reference` records the venue evidence. A `measured_curve` uses `net_samples_x_height_m` as ordered `[x, height]` pairs including both posts and the center.

#### Event localization and uncertainty

`s4_geometry.v6` searches for a common position of two free flights around each labelled or detected event. Each candidate divides the observed samples in two. The candidates are ranked by how well their two flights explain the same samples: the search interval and about 0.10 seconds on either side of it. Ranking each candidate on its own neighbouring samples would favour a smooth stretch before or after the contact. The best candidate is then measured with about 0.10 seconds of observations per side, with at least three valid samples on each side and at most two missing samples between the sides. If it lacks this support or fails the checks below, the event is held. A lower-ranked candidate does not replace it. Adjacent events limit the support and breaks in event coverage cut it. These limits leave two exceptions. A break inside the search interval gives the candidates on its two sides different samples, so a smooth flight on one side can outrank the contact on the other and hold the event. A contact with fewer than three samples up to a limit has no candidate, and a neighbouring one can be saved in its place. The fit uses the local second-order expansion of the [shared force model](../../utils/physics/ball/dynamics.py), including gravity and quadratic drag. The drag coefficients are 0.035 m⁻¹ for soft tennis and 0.018 m⁻¹ for tennis. Both flights share a fitted time and use separate velocities at the contact. The outgoing velocity gives the reported speed and heading. Racket hits require a measurable velocity change. Ground impacts require a descending flight followed by an ascending flight and use the ball radius as the ball-centre height.

The fitter checks sample residuals, separation of the two flights, the timing constraint and, for a bounce, the height near the ground. Failure reasons travel with the original event and any rejected candidate. For successful fits, `quality_json.contact.fit` and `quality_json.first_bounce_evidence.fit` record the subframe time, XYZ, axis-wise error, the two sample windows, their residuals, and the time from their closest observations. The axis errors combine regression uncertainty at impact, motion over the timing error and disagreement between the two flights. Clipping a fitted time to the outer search boundary adds the clipped time shift to the timing error. At a bounce the axis errors also cover the horizontal change from projecting each flight independently to ball-centre height when that crossing is in the search interval. The estimated time and coordinates are stored in the S4 columns. Frame columns retain the original event anchors. A contact with an unresolved fit carries its event time as the row's timeline anchor and a NULL position. `observed` means the fit used measured 3D support throughout. `estimated` means at least one supporting sample was estimated.

The first eligible bounce before another hit supplies landing geometry. A self-court bounce, dead-ball bounce or gap in the supported flight can leave landing measurements NULL with a reason. Analysis coordinates rotate both horizontal axes for hitters on +Y, so positive analysis Y points to the opponent. Landing depth is the signed distance from the opponent's baseline. The line test uses the overlap of the projected ball disk and the receiving region. Serves use the diagonal service box inferred from the fitted contact X interval. The call is `uncertain` if the fitted position interval admits multiple calls. Its horizontal error on each axis has a 0.15 m floor. The floor was calibrated on the Meiji training-split landing references. In the initial paired-flight fits the absolute margins of the two disagreeing nominal calls were 0.059 and 0.081 m, and the 95th percentile of the larger of the two horizontal errors was 0.126 m. Each axis also covers the change in position over the height error at the local flight slope. The height budget adds 0.075 m to the measured height residual, rounding up the Meiji training-split 90th percentile of 0.071 m. The line call uses the larger horizontal sensitivity of the two flights. This allows a shallow impact whose timing is sensitive to height to span a line even when the fitted ground roots fall outside the search interval. The evidence stores this height budget, the actual line-call bounds and the candidate outcomes. A geometric line call supplies no point outcome.

`s4_bins.v3` applies the fitted position intervals to 0.5 m contact-height bins, three equal court-width lanes and depth bins below 0 m, [0, 2) m, [2, 4) m and [4, ∞) m. Course uses the fitted X intervals at both contacts. A bin is withheld when its interval intersects another bin or its required geometry is unresolved. Saved evidence includes the candidates and reasons.

The net-plane crossing remains a separate observation from consecutive valid frames. Exact-plane samples require a transition between opposite sides. A run of exact zeros records the first sampled entry. The first crossing towards the opponent is primary. Its time since contact requires a fitted contact time. The absolute crossing time remains available independently. A closed, fully observed arc can confirm no crossing. Coverage gaps and open clip tails can leave crossings unknown. Excluded contacts end shot attribution.

Old rows from `s4_geometry.v2` through `s4_geometry.v4` are read with `s4_bins.v2` and their saved timing-window decisions. `s4_geometry.v5` ranked each candidate time on its own neighbouring samples. Its rows have the fields of `s4_geometry.v6` and are read in the same way. The statistics and fact ledger require one bin version per match generation and one supported S4 row per event, and reject a match with both v5 and v6 rows. Re-extract the pinned annotation run or reingest Auto observations to create `s4_geometry.v6`, then generate the statistics again. Re-extraction replaces the derived S4 rows atomically. The Auto input digest includes the S4 version, so reingesting the same observations starts a new run and keeps the old one.

Statistics use the fitted S4 landing and its error interval for geometric line calls. The [point rules](point_outcome/README.md#inputs-and-rule-evidence) judge landings using observed positions in the bounce timing window and flight bounds. These methods can disagree on the same landing.

### Stroke and contact-zone analysis

The five stroke conditions cover `forehand`, `backhand`, `volley_forehand`, `volley_backhand` and `smash`. A stroke condition excludes a missing subtype and `volley_center` from its denominator. Zone conditions include those contacts when their role establishes a non-serve shot. The generation receipt's `shot_analysis` records unknown subtypes by reason across the input, including excluded annotations. It also records center volleys and withheld zones among the shots available for analysis.

`contact_zone.v2` uses distance from the net, `abs(y)` in metres, in the same court frame as S4. The standard service line lies at 6.40 m and the baseline at 11.885 m. The one-metre band on either side of each line defines the following intervals.

| Zone | Distance from the net |
|---|---|
| `net_front` | [0, 5.40) |
| `service_line` | [5.40, 7.40) |
| `midcourt` | [7.40, 10.885) |
| `baseline` | [10.885, 12.885) |
| `behind_baseline` | [12.885, ∞) |

A contact zone is withheld when the fitted Y interval spans a boundary, the fit fails, or overlapping views disagree. For a boundary hold, the fact ledger carries each zone intersected by the error interval as an unranked candidate. A saved legacy `contact_zone.v1` row retains its timing-window decision and representative-zone estimate where available.

`metrics generate` saves cells by scoring side and by attributed hitter for every stroke, zone and combination. Each cell records the contact-zone version of the geometry used. The five miss rates use the same immediate-outcome population. The four subtypes are net error, long, wide, and long and wide. An authorized decisive S4 observed landing can provide a reference when it agrees with other known shot evidence. Reviewed terminal decisions take precedence. Outcome-dependent adjudication contributes bounds, including when a net stop is the only confirmation route. Speed and height use finite measurements in km/h and metres. For means, both counts represent measured contacts and `confirmation_evidence.measurement_sum` records the sum.

Geometry starting with `s4_geometry.v3` stores `shot_trajectory.v1` in `shot_geometry_features.quality_json` with the pins of the geometry input. Each tuple is `[t, x, y, z]` in source court coordinates, with seconds since contact and position in metres. The first bounce or an earlier shot boundary ends the path. The decimation stride is `ceil(fps / 15)` frames. Each continuous run keeps its first and last samples. Draw each run separately to preserve tracking gaps. An annotation coverage gap ends the shot's supported path. Missing samples and geometry have explicit reasons. The selected geometry row supplies both the positions and their trajectory when a contact has several clip copies.

Run `db upgrade` to allow the new bounds cells in revision `0011`. A downgrade past that revision requires a database without these snapshots. [Web representation](../../tennis_web/backend/README.md#ショットと欠測)

## Event streams and input policies

Each ingested clip selects one `event_streams` row. The row records `source_kind` (`annotation`, `rule` or `model`), producer, producer version, input SHA-256 and half-open frame coverage. Stream status describes complete, partial or absent coverage. Confidence is optional at stream and event level. The detailed annotation confidence category remains in the event's `status`. The V3 rule's numeric confidence is its detector score. It has no probability calibration.

Auto verifies V3 detector candidates with short flights. It consolidates pairs of racket contacts when the extended fits support one impact within reach of an identified player and every sample used has at least two directly observed input views. When V3 assigns both candidates to the same track, the other observed players must be outside racket reach around the alternative candidate. For candidates assigned to different players, the interval must be shorter than the travel time between their positions at the reconstruction speed limit. Point inference, hitter attribution and S4 share the resulting contact localization. A `certain` bounce keeps its original V3 frame and requires direct input views, low residuals, a resolvable speed change and agreement between the ground projections. The stream saves each unconfirmed interval and its reason. A point that requires proof of continuous flight can hold on that interval. [Auto contact refinement](contact_refinement.py)

Each refined ingest uses one producer and configuration digest, including clips with zero inferred points. Ingest, fact projection and statistics all validate this scope. The stored V3 detector and observed contact replay v2 streams retain their original producer contracts.

`ball_events.adopted` records the detailed annotation decision. `statistical_eligible` records whether the selected observation can enter statistics. Point membership, event status and attribution still affect metric eligibility. V3 rule contacts at a ball tracking gap remain available as evidence and have `statistical_eligible=false`. The `net` kind describes a contact with the net. The S4 `net_plane_crossings` table records the time and geometry of plane crossings separately.

Use `metrics generate --mode gt|hybrid|auto|annotated_sequence|reviewed_sequence` with the matching ingest scope. Every snapshot stores `filters.mode` and `filters.input_policy` alongside its generation digest. The policy records permitted sources for events, hitters, player IDs, scores, point winners, terminal causes, line calls and serve attempts. A source outside the selected policy causes a generation error. A missing permitted input stays missing. A generation and its evidence lookup use the same policy and input pins.

- **GT** is the default. It uses detailed annotations, the hitter rule, annotation identities when supplied, the confirmed `projects.json` ledger, and the reviewed or annotation-derived terminal and serve evidence. Terminal cause provenance follows the [metric dictionary](metrics.py).
- **Hybrid** requires `--input-policy` with all eight facts specified. `ingest --mode hybrid` uses the match's annotation stream, confirmed scores and automatic identities. After ingest, run `hitter`, `geometry` and `identity` for the generated scope. Winner, terminal cause and serve-attempt policies using `point_rule` require a rule stream.
- **Auto** ingests a label-free observation graph. It uses the selected rule or model event stream, the hitter rule, automatic IDs and geometric flight evidence. The state machine supplies `point_rule` winners, causes and serve attempts for rule streams. The score source is `auto_score` with anchor policy `P0`, and `outcome_gt` is null.
- **Annotated sequence** uses detailed event annotations, reconstructed ball and player observations, and one pinned identity condition. Its `match_sequence` results depend on the supplied labels. Select Auto when the detailed labels are unavailable.
- **Reviewed sequence** generates statistics from a bounded sequence scope with confirmed ledger scores and a selected point outcome GT release. The [reviewed outcome import](#bind-reviewed-outcomes-to-a-bounded-sequence) keeps the underlying sequence and its observations available independently.

The offline [detailed annotation sequence benchmark](point_outcome/README.md#match-sequence-benchmark-with-detailed-annotations) uses its own input condition and evaluation entry point.

Save this JSON as the Hybrid policy for the current producers.

```json
{
  "events": ["annotation"],
  "hitter": ["rule"],
  "player_id": ["auto_link"],
  "score": ["projects_json"],
  "point_winner": ["projects_json"],
  "terminal_cause": ["manual_confirmed", "derived_annotation_score"],
  "line_call": ["geometry", "manual_confirmed", "derived_annotation_score"],
  "serve_attempt": ["manual_confirmed", "derived_annotation_score"]
}
```

### Store and inspect an annotated match sequence

Upgrade to revision `0009`. This revision adds the match sequence tables and preserves existing runs and statistics. Supply the match directory. The reader constructs player candidates from the match and chosen identity condition. The observed timeline and `jsta-2021.v1` determine the legal transitions. Choose a terminal mode and [sequence rules](point_outcome/README.md#whole-match-confirmation-evaluation). With `bounded_single_point`, A is the first serving team and the opening end uses the first clip's measured serve. With `legacy`, the first serving team and end stay unknown as in C21. The individual service order starts unknown in both cases. The flags for Human Annotation scores, manual supplements, and custom match settings are unavailable in this mode. Outcome GT and visual serve evidence belong to the separate evaluator.

The [court end projection](player_observations/court_ends.py) verifies the candidate document against the SHA-256 in `match_sequence_runs.input_pins`. It uses resolved evidence from the serve attempt whose clip, source event ID and frame equal the persisted point's opening anchor. When a legacy ingest leaves the team labels unanchored, the observed opening roster supplies display labels. A bounded run can align those labels using the same measured opening serve or persisted scoring-pair assignments. The projection provides display-side labels, court ends, and reasons for withheld positions, including an unregistered SHA-256.

```bash
analytics=(.venv/bin/python -m src.tennis_scene.analytics)
"${analytics[@]}" ingest --mode annotated_sequence --owner-team "$owner" \
  --match-directory "$match" --manifest-sha256 "$manifest" --clip-boundaries observed \
  --sequence-terminal-mode unconstrained \
  --sequence-rules bounded_single_point \
  --sequence-identity match_default --sequence-player-output "$player_observations"

scope=(--match-directory "$match" --manifest-sha256 "$manifest" --owner-team "$owner" --ingest-run "$ingest_id")
"${analytics[@]}" hitter "${scope[@]}"
"${analytics[@]}" geometry "${scope[@]}"
"${analytics[@]}" identity "${scope[@]}"
"${analytics[@]}" metrics generate --mode annotated_sequence --owner-team "$owner" \
  --match-context "$match_id" --manifest-sha256 "$manifest" --identity-manifest-sha256 "$manifest"
"${analytics[@]}" metrics evidence --owner-team "$owner" --id "$snapshot_id"
```

For the GT ID diagnostic, pass `--sequence-identity gt_id`. It reads the identity
reference under `evaluation/`. Each condition has its own match context and
output digest. Attempts projected from the sequence keep their recorded source
when identity spans are written.

- `match_sequence_runs` identifies the inference version, settings, input hashes and result digest. `match_sequence_points` stores the observed opening or uncovered interval, each field's confirmed value, candidates, score bounds and holds, plus the source contacts and possible attempts.
- `match_sequence_options` records local point, service and boundary alternatives, including unsupported choices and the reason. `match_sequence_transitions` keeps the connected minimum-rejection edges, ordered states and evidence charges. It preserves the association between the score, winner, service context and game boundary on each edge.
- Confirmation requires agreement on the opening serve and field value across all complete minimum-rejection paths. The common point and attempt tables receive the matching consensus rows. The sequence tables retain unprojected candidates for inspection. Under `bounded_single_point`, an infeasible match stores a hold for each clip with `one_point_per_clip_infeasible`.
- The common point boundaries and attempt anchors use the frames of the source events in the release. The sequence facts and option evidence retain the estimated contact timing. Under `bounded_single_point`, each option records the observation window used by the DP and the IDs of the contacts in that window. Evidence lookups resolve those IDs to their original release events. A confirmed sequence end without a unique source event leaves the common point end unset with `terminal_source_event_unresolved`.
- The generation marks inferred scalar cells as `reference`. Service and return point rates use the role, attempt number, and winner from each supported transition as a unit. Outcome-dependent confirmations, including singleton winner or serve-number results, contribute to rate bounds. An unlinked point contributes a hold to point populations, including unreturned-point counts and conditional point rates, with its sequence evidence ID. Individual rally cells use resolved point IDs. Shot and landing rates retain their contact and observed-landing populations.
- The terminal event and terminal cause have separate consensus. A confirmed event supplies its frame uncertainty to the rally calculation even when the cause is held.
- `metrics evidence` follows sequence projections, transitions and contacts to the pinned camera-frame locations. Scored A/B and the end occupied by a registered pair are distinct facts. Pair statistics require resolved attribution.

Downgrading to `0008` requires a database without annotated sequence data.

### Build the Auto graph

The reader takes the match's `scene_assembly` arrays for ball and local player
tracks. It checks the selected automatic identity links against the match
inventory and aligns the link rows to the observed player axis.
[Production player identity linker](../README.md#動画内の匿名選手id連結)

```bash
.venv/bin/python -m src.tennis_scene.analytics ingest --mode auto \
  --match-directory "$match" --manifest-sha256 "$manifest" \
  --clip-boundaries oracle --match-settings "$match_settings" --owner-team 1
.venv/bin/python -m src.tennis_scene.analytics metrics generate --mode auto \
  --owner-team 1 --match-context "$auto_match_context_id" \
  --manifest-sha256 "$manifest" --identity-manifest-sha256 "$manifest"
```

Use `--clip-boundaries oracle` to use the existing clip boundaries, or
`--clip-boundaries observed` to infer points within the supplied timeline.

```json
{
  "rules": {"type": "soft_tennis", "match_games": 9},
  "match_format": "doubles",
  "first_server": "A",
  "initial_score": {"games": [0, 0], "points": [0, 0]},
  "team_a_court_side": 1
}
```

Auto derives the stream, hitter estimates, flight geometry, identity maps and court pairs in one transaction. `team_a_court_side` anchors team A at the opening serve. Meiji's opening serve was observed at Y = +11.313 m, and the settings name A as the first server, so the anchor is +1. S3 follows the same pair ID after end changes. An absent anchor or conflicting roster leaves A/B unresolved with a reason. The same S3 shot attribution joins these rows. Geometry line calls remain diagnostic in this version. Shot counts and detailed type shares for supported model contacts are reference estimates on the clip timeline. [Pair assignments](db/identity.py)

### Infer points from the rule stream

Auto runs the [point state machine](point_outcome/README.md) on each clip's rule stream and ball trajectory. The adapter reads the fitted contact time for consolidated candidates. The point-outcome evaluation calls the same functions in `point_outcome/auto_point.py`. With `--clip-boundaries oracle`, the whole clip is one point. With `observed`, the first segment starts at frame 0. A later serve candidate opens a new segment after a 4.0 s gap in eligible shots. An undecided point continues when the next serve repeats the end and service court (the sign of court x) of its last serve attempt, or the current segment contains no serve attempt. A model stream without rule detector evidence records `point_inference_requires_rule_stream`.

Each segment saves a `point_outcome_predictions` row with `input_mode=auto_events`, the cited `event_stream_id`, the settings and an input digest. Its point row cites that prediction through `outcome_prediction_id`. A decided cause has `terminal_cause_source=point_rule`. An undecided point keeps `unknown` and its hold reason in `evidence_json`. The point ends at the terminal contact, or at the segment end while undecided. Contacts inside these bounds get the point ID. Contacts outside them have the reason `outside_inferred_points`. Serve attempts have `source_kind=point_rule` and the rule that set each number. The S3 court pairs at the first serve and at the terminal frame map the server and winner sides to A/B. A side without exactly one pair or scoring team keeps a reason. `match_point_key` is `auto:<clip_id>:<point_key>` unless clips overlap in source time.

`point.played_count` counts segments whose point identity is resolved. Raw outcome counts retain the resolved observations and their coverage. Rule winners, terminal calls and serve calls have outcome-dependent evidence, so rate cells use their IDs as exclusions and report bounds under the common counting rules. Unknown observations are reported separately. This also applies to wins after numbered serves and wins in shot or landing bins. Error assessments stay undetermined. Predicted contact counts retain their coverage and clip-local populations. Contact-level outcomes require their metric's certainty rules. The ingest summary records the settings used for geometry and the A/B anchor. [Confirmation routes and populations](statistics_confirmation.py)

### Restore scores in Auto

Auto starts from the operator's `initial_score` and `team_a_court_side` and applies stored rule points in source-time and segment order. An accepted point with an unknown winner supplies two possible transitions. Candidates merge when their normalized counts, current set's opening server, A's court end and hard-tennis tiebreak end phase agree. The policy `service` filters by the observed serving team only when exactly one S3 assignment supports it. The alternative `service_and_end` additionally checks the observed court end, using the rules' changes of ends. A later observation can narrow earlier transitions within the accepted prefix. A start in a later hard-tennis set is held with `initial_service_order_unknown` because the previous sets' game totals are needed to infer service order. [JSTA change-of-ends rules](https://www.jsta.or.jp/about_softtennis/words) · [ITF rules, section 10](https://www.itftennis.com/media/7221/2026-rules-of-tennis-english.pdf)

The ledger reads the boundary type from the ingest's recorded C3 settings and checks it against each clip. A missing, unknown or conflicting boundary type is an input error. Oracle boundaries declare one point per supplied clip. Every listed hold then advances with either winner and keeps the reason in the score evidence. A serve observation still needs a unique S3 assignment. Conflicting S3 assignments, conflicting serves and uncertainty about a serve restart or event order leave the serve observation unused. A valid serve observation can still exhaust the score candidates and stop the ledger. Unknown hold reasons are rejected under both boundary types.

| Rule point hold reason | Observed boundary action | Evidence |
|---|---|---|
| null | Advance | C3 supplies the point without a hold. |
| `no_decisive_contact`, `second_bounce_side_unresolved`, `net_stopped` | Advance with either winner | The terminal evidence leaves the result open. |
| `hitter_side_unknown`, `intercepted_before_bounce`, `landing_unavailable`, `near_line`, `no_landing`, `self_court_bounce`, `service_box_side_unknown`, `uncertain_landing` | Advance with either winner | The contact or landing geometry leaves the result open. |
| `point_truncated`, `tracking_gap`, `uncertain_contact`, `serve_result_unknown` | Advance with either winner | Evidence for a known opening ends before the outcome or leaves the flight unresolved. |
| `contact_side_unknown`, `no_live_contact`, `point_start_unresolved`, `serve_contact_uncertain`, `serve_not_observed` | Stop | C3 cannot establish the opening or the serving side for every case represented by these reasons. |
| `ambiguous_event_order`, `legal_serve_followed_by_serve`, `multiple_points_or_server_conflict`, `serve_restart_tracking_gap`, `serve_restart_unknown_contact`, `serve_restart_unresolved`, `service_fault_followed_by_return` | Stop | An unexpected restart or uncertain attempt order can change the number of points or the server. |
| `first_fault_without_second_serve`, `let_after_bounce`, `serve_attempt_number_unknown`, `serve_volley_net_contact_unresolved`, `service_let`, `service_let_without_replay` | Stop | The segment may contain only a fault or replay, leaving the existence of a scored point uncertain. |
| `bounce_outside_point`, `net_fault_followed_by_contact`, `point_boundary`, `same_side_or_unresolved_consecutive_contacts`, `terminal_landing_followed_by_contact`, `unknown_contact`, `unknown_event` | Stop | The point boundary or continuity of live play is unresolved. |

The ingest records its observation policy and the limit of 1,024 distinct states per point. The point's `evidence_json.score_reconstruction` contains the surviving transitions, the C3/S3 observations used to constrain them and the forward-pass counts. Its `game_counts` shows per-team estimates before and after the point, with bounds where the candidates disagree. A unique before/after score pair uses `points.score_status=auto` and `points.score_source=auto_score`. A missing point, overlapping point identity, empty candidate set or limit violation stops the ledger with a reason. An empty clip records its reason in its metadata, and the suffix records `score_chain_interrupted`. Auto uses `P0`. Confirmed-anchor policies `P1` and `P2` are for explicit GT or Hybrid evaluation.

Each possible transition determines whether it supplies a break, game or match point opportunity and gives its result. Service and return game rates require fully observed regular games. Auto score rates treat every potentially eligible unit as outcome-dependent because the rule winner affects which score transitions and opportunities can be observed. Even a singleton score stays outside the independent denominator. Each exclusion records its feasible outcomes in `confirmation_evidence.excluded_units`. The rate bounds let all included exclusions vary between a loss and a win. These intervals describe the covered prefix and its candidate-supported opportunities. A held point or unknown pair participation contributes an unknown reason.

Auto statistics require an `analytics.auto_score.v4` candidate ledger. Reingest the pinned observations if the stored ingest has an older ledger or lacks one. The separate evaluation compares the ledger with the confirmed counts from `projects.json`.

### Register another contact model

Convert the producer's output to an `analytics_model_events_v1` JSON document and pass `--model-events` and its `--model-events-sha256` to Auto ingest. Set `source_kind` to `model`, `producer` to the detector name, `producer_version` to its pinned revision, and `manifest_sha256` to the release pin. The `clips` object gives each clip ID the following fields.

- `input_sha256`, the clip's `scene_assembly` SHA-256
- `coverage`, the sorted half-open ranges where the producer evaluated contacts
- `events`, possibly empty. Each event has a clip-local `source_event_id`, `frame`, `kind`, `status` and Boolean `statistical_eligible`. Optional fields are `subtype`, integer `frame_uncertainty`, `court_side`, `confidence` in [0, 1] and an `evidence` object. Include any model hitter candidates in evidence.

`confidence` is also optional on the clip record. Use `shot`, `bounce`, `net` or `unknown` for contact kind. Use the detailed event subtype vocabulary when the producer predicts one. The importer verifies the file hash, clip inventory, observation hashes, event frames and coverage before writing. Every eligible predicted event frame must fall inside its stream coverage. detailed annotation coverage describes completeness across contacts. A gap can contain individually annotated contacts whose adoption and status remain available. Generate with `--mode auto` and inspect `event_streams` and `metrics evidence` to verify the selected producer. The hitter rule continues to provide persisted attribution until a model hitter producer is connected.

## Regenerate statistics and inspect a cell

```bash
.venv/bin/python -m src.tennis_scene.analytics metrics generate \
  --owner-team 1 --match-context 1 --manifest-sha256 "$event_manifest_sha256" > statistics.json
.venv/bin/python -m src.tennis_scene.analytics metrics evidence --id 42 --owner-team 1
.venv/bin/python -m src.tennis_scene.analytics metrics evidence --id 42 --owner-team 1 --format csv > evidence.csv
```

Pass the ingest manifest SHA-256 for the selected match. When the match has S3 identity inputs, also pass their `--identity-manifest-sha256`. Generation and evidence require a single SceneResult version within the ingest and verify the release, scene and event component pins on annotations, flight arcs and shot features. Crossings inherit those pins through their verified arc and shot references. The generation report returns both manifest pins, the score and supplement hashes, availability by column and clip, outcome bindings, missing reasons, and the persisted snapshot IDs. The same scoped input rows, IDs and definitions reuse the same snapshot IDs. Changes in evidence or definition versions produce a new generation.

The dictionary assigns each metric its own definition version. On upgrade to revision `0005`, snapshots from the previous schema become read-only history and appear with `archived=true` in queries and scoped exports. Their values, definition versions and evidence IDs retain the original interpretation. Run `metrics generate` to create current snapshots with the input policy. Use the newly returned ID for evidence, which verifies that the stored generation matches the current inputs.

Shot statistics join the S3 `shot_attributions` export on `ball_event_id` and use its `global_player_id`, `pair_key` and `scoring_team`. The three linked row IDs (`hitter_estimate_id`, `player_identity_map_id`, `team_pair_assignment_id`) and their respective missing reasons retain the evidence for each attribution. A shot with no matching row has the explicit reason `s3_shot_attribution_missing` for each subject. If persisted identity or pair rows are present, the export must include `shot_attributions`.

Point-level pair participation reads the saved `team_pair_assignments` using `clip_id`, `start_frame`, `end_frame`, `pair_key` and `scoring_team`. Singles receiver lookup also uses the assignment's `resolution_status` and member map IDs to read the covered `player_identity_maps.global_player_id`. Both use the stored intervals. Independent team point and service totals use the confirmed score.

Metrics enumerate A/B and the persisted pair and player keys where the dictionary permits them. Point-only rally metrics use the representative point row ID as subject. A pair uses its verified A/B assignment for scoring. A player uses their verified service, designated receive, or contact role. For doubles without a designated receiver the individual return denominator remains unresolved. The game ID is the last point row of a completed regular game. Its support includes the confirmed sequence from the game's opening score. Game and match point opportunities use the recorded rules and confirmed game bounds.

Results use confirmed point scores and the terminal provenance recorded by ingest. An explicitly bound termination or a covered, confirmed point end can link a net/out loss to the terminal shot. An ace requires a legal serve, a confirmed unreturned win and evidence covering the remaining point. A reviewed second fault and the confirmed receiver win establish a double fault with the supporting attempt and score IDs. A conflicting reviewed terminal cause keeps its value and records the conflict. Service lets stay out of contact and first-serve populations.

S3's `overlapping_observations` associate one persisted attempt with its clip-local contacts. The local return and rally sequences use these observations while the statistics count the physical attempt once. S3 point-context holds carry their reason into contact and serve eligibility.

The source of truth for GT populations, confirmation routes and their symmetry is [`CONFIRMATION_POLICIES`](statistics_confirmation.py). Snapshots store `filters.confirmation_evidence` with the population, unit, counts by confirmation route and any applicable S3 numbering basis. Outcome-dependent exclusions retain the unit ID, reason and route. The generation JSON, normalized JSON/CSV export and evidence queries expose the same fields.

Strict statistics read the adopted contact, hitter, player identity, court pair, scoring team, landing, serve, point result and score fields from the fact ledger. The metric code still decides which adopted observations answer the metric's question:

- Point and contact populations use the canonical boundaries and collapse overlapping observations before forming denominators. The contact-count and subtype-share references may use clip-local eligible detections without an established point boundary.
- Point roles and conditional cells select their own service, return, receiver, shot, category and court-bin populations. They preserve missing membership when the selected observations cannot assign a subject or a condition.
- Confirmation routes describe whether the evidence supplies both possible results for that metric. The route can put a unit in a bounds calculation while its underlying facts remain available for other metrics.
- Game and score-opportunity populations require a complete game or consider the allowed score transitions when an opportunity is uncertain. An individual point's score alone does not establish either population.
- Reviewed forced-error assessments, full rally-coverage checks and player position samples have separate inputs. Their populations follow the respective metric definitions.

Predicted shot counts and subtype shares use [`PREDICTED_CONTACT_POLICIES`](statistics_confirmation.py) and carry the producer kind, stream IDs and coverage in the cell evidence. Their unit is one eligible predicted contact on a clip timeline. If two clips overlap, each predicted contact retains its own clip ID, frame and stream in the evidence query.

Alembic revision `0005` adds `estimate_kind`, `lower_bound` and `upper_bound`. A scalar has kind `exact` for resolved evidence or `reference` when derived from predicted contacts, IDs or geometric line candidates. A biased rate with independent numerator `n`, independent denominator `d` and `m` outcome-dependent exclusions has kind `bounds` and a NULL `value`. Its endpoints are `n/(d+m)` and `(n+m)/(d+m)`. Only those excluded units enter the interval. Unknown coverage and other excluded units retain their own counts. A cell without a scalar or a range has kind `unavailable`. The `status` field describes independent observation coverage. The report gives a separate count for each estimate kind.

Statistics generation `analytics_statistics.v21` saves `ledger_practical.v2` under `filters.confirmation_evidence.practical_estimate`. Pass the train-derived policy with `metrics generate --fact-policy <path>`. The default calculation uses confirmed ledger observations. [Best estimates](#best-estimates-and-hold-counts) have a separate generation. With a policy, the practical reading admits confirmed observations, `relax`, `estimate` and predictions from groups without independent train comparisons. Rejected predictions and holds without a prediction stay unresolved. The generation includes the exact policy SHA-256. It saves that digest with the cells and stores the policy document once in the same generation. Tennis Web validates the document and uses its reading for both shot and serve rows.

For sequence statistics, audit the same `--statistics-mode` as `metrics generate --mode`. A policy from the annotation-only sequence has a different scope from the reviewed sequence, even when both share one ingest. Regenerate a historical statistics generation to trace it with `metrics evidence`. The saved cells remain in scoped exports.

Rates divide the practical numerator by its denominator. Means divide the sum of admitted measurements by their count. Counts report the practical numerator. The scalar is null when the denominator is empty. The practical evidence counts a sample once in `estimated_count` when it used a reported source. It counts every distinct source used by that sample in `by_source`. A reported estimate can cite both the kind of evidence and the basis that admitted it.

| Previous source | Source in the ledger calculation |
| --- | --- |
| `outcome_dependent` | The adopted fact's `policy_relax`, `measured_estimate` or `unverified_estimate` basis. Continued play usually supplies an unverified prediction because the reference uses the same observation. |
| `inferred_winner` | `inferred_winner` for an already confirmed point-rule winner. A held winner carries its admission basis. |
| `most_likely_path` | The admission basis of each adopted fact used for a score or winner. A rejected path prediction supplies no value. |
| `observed_landing` | `observed_landing` when the metric uses the adopted geometry call. |
| `estimated_landing` | `estimated_landing` and the admission basis when the metric uses an estimated landing. |
| `nominal_line_call` | `nominal_line_call` and the admission basis for an adopted nominal call. |
| `nearest_bin` | `nearest_bin` and the admission basis for an adopted nominal bin. |
| `estimated_measurement` | `estimated_measurement` and the admission basis for an adopted outgoing speed or contact height estimate. |

A practical rate per point includes optional `lower_bound`, `upper_bound` and `unresolved_point_count` when its population contains a resolved or unresolved point. With practical numerator `n`, denominator `d` and `m` unresolved points, the interval is `[n/(d+m), (n+m)/(d+m)]`. The scalar uses the known population. When every eligible point is unresolved, the interval is `[0, 1]` and the scalar is null. A point known to lie outside the condition stays outside the interval.

Conditional cells use the saved [S4 bin version](#event-localization-and-uncertainty). A point with no qualifying observation is excluded when full coverage establishes that it is outside the condition. Missing annotation, unknown bounds, an unobserved possible landing or truncation leave membership unknown. A bin counts each qualifying canonical point once. Observed landings and contact measurements supply the bins under any line policy. Geometry line calls require `geometry` in `line_call`. Cross-clip copies use source time within the combined sampling tolerance for the same `MatchPointId`. [Point outcome GT](#point-outcome-gt-for-development-and-evaluation)

Cell evidence contains the numerator and denominator source rows and their support, plus outcome-dependent exclusions with their reason and confirmation route. Terminal cause cells include the bound shot, related events and relevant serve attempts. Pair point cells include the assignments used for scoring and their source-frame intervals. Evidence includes pinned scene assets, the camera source frames and annotation, estimate, geometry and manual provenance. The normalized match export includes the persisted snapshots and their underlying tables.

### Serve analysis by court side and point result

Serve analysis joins the persisted attempt and the canonical point to the pre-point score and winner in the human-confirmed `projects.json` ledger. Even point totals mean deuce and odd totals mean ad. The score side of a no-ad deciding point stays unresolved because the score count does not record the court choice. Compare the score side with the S4 service-box verdict, which tests the fitted ball X interval in the server's direction of play. A missing fit, centre-line ambiguity or disagreement leaves the serve side unresolved. Opposite S4 verdicts across overlapping views of the same attempt also leave the side unresolved. S4 saves the verdict in `quality_json.contact_x_side`. Geometry `s4_geometry.v4` records the corresponding verdict over its original timing window.

Numbering and the in, fault or let result keep separate evidence. A conflicting GT field is held while the API can show the agreed fields. Numbering that depends on the attempt result can be shown with its restriction. A certain `service_let` annotation can resolve a missing result and supply the annotation's event ID. A result disputed across overlapping serve observations stays unresolved.

`metrics generate` stores `serve.type_share`, `serve.course_share` and `serve.mean_speed` for the serving team and the attributed server, by serve side and the human-confirmed result of the point. Both attempts of a point share that result. Known lets are excluded. Each metric keeps its own resolved denominator and holds an unresolved result with the same reason as the serve row. The course describes the observed first bounce across the lateral thirds of the diagonal service box, from the centre line (`t`) to `body` and `wide`. Each boundary belongs to the outer bin. Both strict and practical v5 course readings hold if the landing fit spans a third boundary or the diagonal court-half boundary. A bounce past the wide sideline can still be `wide` if it is in the diagonal half. The mean uses the observed or estimated S4 outgoing speed converted to km/h. These descriptive cells report reference values when measured observations are available. [Versioned definitions](metrics.py)

The practical first-serve in rate fills an unrecorded call from an eligible service-box landing on a single independently numbered first attempt. The practical course checks the same landing region and conflicts and retains the confirmed point-outcome and reconciled serve-side conditions. An existing course backed by an observed bounce and a recorded result can still contribute when its attempt number depends on the result. Adopting a representative bounce or filling an unrecorded result requires independent numbering.

Analytics revision `0012` registers the two serve share metrics with the snapshot schema. Generate the statistics again to publish the new cells. The API uses the stored S4 ball trajectory format from [stroke and contact-zone analysis](#stroke-and-contact-zone-analysis).

## Point outcome GT for development and evaluation

The composed match outcome reference labels each point's terminal cause, deciding contact, terminal event, winner and serve attempts, with confidence, rationale, evidence and reviewer. It covers terminal shots and serve attempts only, not a line call for every shot. It is a reference for development, evaluation and correction. Auto modules never reach it through imports, as `tests/unit/tennis_scene/analytics/outcome_gt/test_auto_boundary.py` checks.

```bash
.venv/bin/python -m src.tennis_scene.analytics outcome-gt store \
  --match-directory "$match_directory" \
  --match-directory "$match" --manifest-sha256 "$manifest_sha256" \
  --ingest-run 1 --owner-team 1
gt_policy=(--terminal-gt-sha256 "$terminal_gt_sha256" \
  --terminal-gt-sources ai_draft,human_reviewed,human_corrected --terminal-gt-min-confidence high)
.venv/bin/python -m src.tennis_scene.analytics metrics generate \
  --owner-team 1 --match-context 1 --manifest-sha256 "$manifest_sha256" "${gt_policy[@]}" > statistics_gt.json
.venv/bin/python -m src.tennis_scene.analytics outcome-gt line-calls \
  --owner-team 1 --match-context 1 "${gt_policy[@]}" > line_calls.json
```

Provide `--match-directory` to compose `ai_annotation/ball_events/` with `human_annotation/point_outcome_review.json`. The store checks the ingest manifest and the clip inventory, original frame grids and cited contacts. Use the returned `gt_sha256` as `terminal_gt_sha256` in the policy. Supply the human score digest and DATA root for a bounded sequence. Identical inputs reuse the database rows.

Serve observations are read from each point estimate and associated with the same contact ID. The store records explicit observations, returns after bounces and visually confirmed aces as separate evidence bases. Missing or unclassified evidence records the hold reason.

Supply all three flags to select outcome GT. GT mode allows the selected label source kinds. Hybrid grants each selected kind through `terminal_cause` or `serve_attempt`, and authorizes derived line calls through `line_call`. The common input policy checks these permissions before reading the GT tables. Auto rejects the selection. The recommended starting selection is all three source kinds at minimum confidence `high`. The minimum applies to the whole label, including its serve attempts. An unselected source or low confidence leaves the cause unknown with `terminal_gt_source_not_selected` or `terminal_gt_below_min_confidence`. A GT cause of `unknown` gives `terminal_gt_cause_unknown`, and a point without a label gives `terminal_gt_label_missing`. The snapshot stores the selection at `filters.input_policy.outcome_gt`. The generation fingerprint includes the GT rows when a selection is active.

`--terminal-gt-min-confidence medium` admits `high` and `medium`. Select `low` to admit all three levels. Pass `--terminal-gt-reference-below-high` with the GT selection to store scalar cells that use a `medium` or `low` label as `reference`. The option is recorded as `filters.input_policy.outcome_gt.reference_below_high`. The confirmation routes still determine when a rate requires bounds or has insufficient evidence. A GT label that establishes an eligible second-serve opportunity appears in the cell's label evidence under this policy.

- Cause: an admitted GT cause fills an unknown stored cause, or replaces an agreeing derived cause, with source `outcome_gt`. A manual cause always stays, and a conflicting GT records `terminal_gt_conflicts_with_manual_cause`. A conflict with a derived cause leaves the cause unknown with `terminal_cause_sources_conflict`.
- Terminal shot: the GT deciding contact binds as the terminal shot when it is a resolved contact of the expected team and no contact follows it. Otherwise the cause stays without a bound shot, with the reason. Rally and terminal evidence run through the frame window of the GT terminal event, the bound the derived path also uses, else the GT terminal frame or the point end. A terminal event outside the point is held as `terminal_gt_event_outside_point`.
- Ace: the GT terminal label classifies a point as a `serve_ace` or another known ending. A disagreement with the contact-derived ace leaves it unknown with `outcome_gt_ace_conflict`.
- Serve attempts: in memory only, an admitted GT attempt can supply the result for the same serve contact, with source kind `outcome_gt`. The GT number supplies S3's number when present, with numbering basis `outcome_gt_reviewed_sequence`. Manual attempts retain precedence. A conflict between known fields holds the S3 row with `outcome_gt_serve_conflict`. The GT label follows the serve when it releases an S3 context hold, and follows the receiver's return when the GT supplies the legal serve needed to establish that role. Cells using either fact keep that label, including cells with fixed confirmation routes.
- When GT supplies a legal serve that S3 could not establish, the rally counts and any unreturned-point credit for that serve cite the label. A newly cited label appears in `confirmation_evidence.legal_serve_gt_label_ids` and the normal GT evidence. The reference-below-high policy applies to those cells.

[`CONFIRMATION_POLICIES`](statistics_confirmation.py) defines the eligibility of each route by metric. The v1 GT serve routes for returned serves, aces, net faults and other selected visual observations are outcome-dependent for rates of serve results and landings. These observations can establish a fact and support point context without supplying an independent denominator. The terminal GT reviews every point. Its cause is independent for point-level classifications and outcome-dependent for shot and landing rates, where only the deciding contact receives a GT result. Each `by_route` group with GT labels adds `outcome_gt_sources` (candidates and adopted units by source kind) and `draft_unit_ids` (adopted units that used an AI draft). `confirmation_evidence.outcome_gt_labels` lists the ID, source kind and confidence of each cited label. Source IDs add `*_support_outcome_gt_label_ids`. Evidence returns each label with its release, serve attempts and point.

`conditional.landing_geometry_out_rate` counts S4's decisive line call for each observed landing under the fixed route `geometry_line_call_candidate` and stores a reference estimate. Uncertain calls stay unknown. With `geometry` in `line_call`, GT generates these snapshots in the same scope as the adjudicated `conditional.landing_out_rate` snapshots. Read the geometry metric to display S4's candidates in a demo.

### Bind reviewed outcomes to a bounded sequence

Upgrade to revision `0010`. After storing the `bounded_single_point` sequence, use `outcome-gt store` with `--match-directory`, `--manifest-sha256` and the score ledger pin. This validates the Human Annotation score ledger and the GT file against the same timeline. Each release is stored independently by version. The [Tennis Web build](../../tennis_web/deployment/build-match.sh) reads the AI outcomes and human reviews together. A reviewed cause may cite a contact excluded from the original annotation stream. The original contact eligibility is preserved.

The store binds one point per `clip_id` using the observed opening serve. The first serving team is A, and its opening court end must agree with the stored observation. The label keeps the matched sequence projection, confirmed scores before and after the point, and any hold reason. An unresolved point or a score conflict with the ledger holds its winner and ending. A cause-only conflict holds the cause while the matched ledger still provides the winner. This includes a GT winner end that disagrees with the end implied by the ledger and the observed serve, and the pending human review in [the terminal-cause review](../../../knowledge/runs/run-i3494-terminal-cause-gt-v2/README.md).

Supply the stored GT digest and explicit source kinds to `metrics generate --mode reviewed_sequence`. The minimum confidence defaults to `high` in this mode. The confidence and source selection apply to terminal and serve GT. The winner comes from the pinned `projects.json` ledger. Existing rate rules use the confirmed scores and retain the evidence restrictions on inferred serves. Reviewed snapshots keep the selected input policy and the GT bindings in their generation fingerprint. `metrics evidence` can follow the original sequence projection and the stored binding. The generation receipt also includes the winner, terminal cause, source and hold reasons by clip for comparison with the evaluation and Web API.

For a bound point, the observed serve and ledger map the S3 physical pairs at the opening to their scoring teams. The serving player requires S3 hitter, identity and pair evidence for that contact. Missing or conflicting evidence leaves the affected population unconfirmed. A held clip supplies one unavailable point to statistics and retains all of its original sequence candidates as evidence. Winner-based cells with resolved observations record `confirmation_evidence.winner_source` as `projects_json` alongside their estimate kind.

### Sample player positions in a reviewed sequence

Upgrade to revision `0019_position_support` and rerun `positioning` before
generating either reading. Extraction `player_position.v3` pins one set of rows
for both readings. The observed coordinates, quality and evidence served by
`/positions` keep the `player_position.v1` format. The separate
`player_position_samples.estimation_support` column holds observations for
best-estimate statistics. Downgrading to revision `0018_nullable_gt_winner`
requires that column to be empty.

`positioning` reads the ingested SceneResult v5 and the saved S3 identity and
pair assignments for a reviewed bounded doubles sequence. Use the same
manifest, owner, match and outcome GT policy as `metrics generate`.

```bash
.venv/bin/python -m src.tennis_scene.analytics positioning \
  --match-directory "$match" --manifest-sha256 "$manifest" \
  --owner-team "$OWNER_TEAM_ID" --match-context "$MATCH_CONTEXT_ID" \
  --terminal-gt-sha256 "$TERMINAL_GT_SHA256" \
  --terminal-gt-sources human_reviewed,human_corrected \
  --terminal-gt-min-confidence high
```

`player_position_samples` stores four SceneResult player slots per moment,
including rows with missing coordinates. The moments are eligible annotated
serve contacts, the remaining eligible annotated shot contacts, and the saved
point end. If the sequence cannot supply an end frame, its four end rows
carry `point_end_unresolved`. The extractor samples the original annotation
frame. It records the SceneResult archive, index and manifest digests, the
covering identity and pair evidence, and the score ledger binding. It uses the
horizontal body-root position because the same placement point is available
throughout the player's motion, including when neither foot is on the ground.
The court frame is in metres with the net at Y=0. Positions rotate by 180
degrees when S3 places pair A on the positive end.

The placement masks and rejection code describe the selected frame. The
timing spread is the greatest horizontal displacement within the annotated
frame uncertainty window. The window needs valid positions and the same
identity and pair evidence throughout. This measure estimates the effect of
event timing on the position. A frame with a valid position can still have an
unresolved depth zone if the window crosses a boundary. In
`player_position_zone.v1`, the zones by distance from the net are
`net_to_service_line` below 6.40 m, `service_line_to_baseline` from 6.40 m
through distances below 11.885 m, and `behind_baseline` from 11.885 m onward.

Strict counts the observed zones only. With `--best-estimate`, the following
rules can supply inputs to `position.zone_share` for both players and teams.
They leave the observed rows and the confirmed winner unchanged.

Best estimates exclude contacts in all-camera `no_active_ball` intervals before
applying any position rule. If the end event or the deciding contact required
for an estimated end falls in such an interval, the point retains its candidate
slots with unknown positions. The affected cells cite the clip interval using
`outside_play_no_contact`.

| Rule in `estimated_inputs` | Evidence and limits |
|---|---|
| `zone_at_annotated_frame` | Use a valid root at the annotation frame when the window crosses a zone, extends outside the clip or lacks a position. Also record this rule when a borrowed pair makes the observed root usable. A change of identity or pair across the window alone does not qualify. |
| `zone_from_valid_window_frames` | For an invalid or unobserved root, require at least one valid frame of the same identity inside the uncertainty window. All such frames must agree on one zone. The support records the clipped, half-open window and frame IDs. |
| `nearest_complete_pair_interval_in_clip` | At a pair gap, borrow the nearest complete doubles interval covering the same four unique identity maps. The intervals on either side must agree on pair keys, court ends and scoring sides when both exist. Equal distances use the earlier interval. Resolving a side cannot supply a missing root. |
| `last_adopted_in_point_event` | For an unresolved end, sample the last adopted, eligible in-point annotation of the same point. If the review cites no terminal event, use this frame only for positions, independently of any disputed deciding contact or ending. An explicit human citation at any confidence must agree with the last event and last eligible shot, with no review conflict, winner conflict or terminal hold. |

Rerun `positioning` on earlier v3 extractions to fill the private support for
uncited ends, then regenerate reviewed best estimates. The observed position
rows, strict generation and `/positions` coordinates stay unchanged.

The estimates cite the position row for a zone, the borrowed assignment for a
pair and the annotation event for an end. A membership decision also appears
on the player's opposite outcome because it removes that candidate. An
estimated end also explains why players absent from its four slots were
excluded. If a player's pair remains unresolved at that end, the individual
cell records the membership hold alongside the end estimate.

After extracting, run `metrics generate --mode reviewed_sequence` with the same
inputs. Version 2 of `position.zone_share` counts two candidate slots per side
at each moment matching the selected phase and confirmed point result. Its
denominator counts slots with a supported side and resolved zone. A slot
without a supported side contributes `player_side_unresolved` to that side's
missing count. Individual cells count one attributable slot per moment.
When that slot could belong to the player but the identity or outcome is
unresolved, the cell records a hold. The extraction coverage counts each side-unassigned source row
once under `unassigned_by_reason`. Points with a held winner remain in the
extraction coverage. Points with more contacts contribute more contact
samples. The estimates are reference values when their denominator is
positive and unavailable otherwise. Use `metrics evidence` to see the source
rows of a saved value or
`query player_position_samples --owner-team ...` to inspect the stored samples.
Facts and the QA snapshot use the most recently materialized positioning generation
for each match. After S3 changes, rerun `positioning` to refresh the generation.
If the latest generation cites pair rows outside the current assignment, the
facts and QA snapshot omit that generation. Statistics match position samples to
the input SHA-256 of their requested policy.

### Measure hitter posture at shot contacts

Upgrade to revision `0020_shot_pose`. `shot-pose` reads the same reviewed
bounded sequence as `positioning`, with the same arguments, and stores
`shot_pose.v1` in `shot_pose_samples`. `match-build` runs it after
`positioning` for `reviewed_sequence`.

```bash
.venv/bin/python -m src.tennis_scene.analytics shot-pose \
  --match-directory "$match" --manifest-sha256 "$manifest" \
  --owner-team "$OWNER_TEAM_ID" --match-context "$MATCH_CONTEXT_ID" \
  --terminal-gt-sha256 "$TERMINAL_GT_SHA256" \
  --terminal-gt-sources human_reviewed,human_corrected \
  --terminal-gt-min-confidence high
```

There is one row per canonical contact of each eligible in-point annotated shot.
The row uses the S2 hitter slot on the pinned SceneResult v5 archive. The
definitions, gates and outcome rule reproduce
[the V6 study](../../../knowledge/runs/run-meiji-v6-shot-pose/README.md).
The constants are in [`shot_pose_contract.py`](shot_pose_contract.py).

| Column | Rule |
|---|---|
| `trunk_lean_deg` | Angle between the hip-to-shoulder midpoint axis and +Z. |
| `knee_flexion_deg` | Mean over both legs of 180° minus the hip-knee-ankle angle. |
| `*_missing_reason` | The first failing step: `contact_input_missing` or `window_input_missing` from the 3D mask and identity, then `weak_views`, `timing_window_incomplete` and `timing_sensitivity_exceeded`. |
| `pose_missing_reason` | `hitter_estimate_missing`, `hitter_unresolved`, `hitter_track_missing`, `hitter_scene_lineage_mismatch` or `scene_identity_unknown`. These rows have no features and no skeleton. |
| `outcome`, `outcome_basis`, `miss_kind`, `outcome_held_reason` | The outcome is `success`, `miss` or `held` from the contact's own confirmation. The point result is not used. |
| `skeleton_json` | COCO17 joints and the ball for frames −0.40 s to +0.20 s, in SceneResult court coordinates. |

A joint counts only where `player_kp_3d_vis` holds, the slot shows the
contact's frame identity and the player is observed. At least two views must
support it. A view supports a joint when its confidence is at least 0.30,
the observation lies inside the image, the joint is in front of the camera and
the reprojection residual is at most 20 px at 1080 rows. Each feature is the
median over ±50 ms. At least 80% of that window must be measurable, and
frames outside the clip count as missing. Every candidate frame within the
annotated `frame_uncertainty` must give a value. The values may differ from
the annotated frame's value by at most 8° for the trunk and 12° for the knees.
Nothing is interpolated. The skeleton shows only the joints that pass the same
joint gates. Its window covers the take-back and follow-through, the study's
−250 ms to +150 ms quality window and the widest contact uncertainty of 5
frames. The Web API turns the skeleton into the shot list's court frame when
it reads the row.

Rows are keyed by `shot_pose_input_sha256`, the strict positioning-input
fingerprint under `shot_pose.v1`. They are not a statistics input, so
extraction leaves the saved generation current. A repeated extraction must
match the saved rows. The receipt reports coverage, group summaries and
`scene_player_mismatches`. That count records SceneResult frame identities
that differ from the attributed global player. Group summaries come from
`shot_pose_groups` and are computed when a row is read. They cover a player,
stroke and outcome, and each miss kind separately. Quartiles require five
measured shots from five points.

### Measure where the ball was met

[`contact_form.v1`](contact_form.py) joins two saved results when a row is
read: the ball at the fitted contact time of the `s4_geometry.v6` shot
geometry, and the hips of the `shot_pose.v1` skeleton window. Nothing is
stored, so a change of definition needs no extraction.

| Measure | Rule |
|---|---|
| `height_m` | Height of the ball centre at the fitted contact time. |
| `front_m` | Ball ahead of the hip midpoint, towards the net. Negative behind the hips. |
| `side_m` | Distance of the ball from the hip midpoint along the net. |
| `speed_mps`, `forward_speed_mps` | Horizontal speed of the hip midpoint, and its part towards the net. |

The hip midpoint and its velocity come from a quadratic fit over ±0.10 s
around the fitted contact. Both hips must pass the joint gates in at least 80%
of the frames of that window. A contact without an accepted fit keeps the
reason of the fit (`fit_missing_reason`), and is not replaced by the annotated
frame. A fit below the ground is held as `contact_below_ground`.

Which measures are reliable enough to show was decided by comparing disjoint
camera pairs in
[the contact form study](../../../knowledge/runs/run-meiji-contact-form/README.md).
The hip speed of a serve is not, so a reader must hold it with
`hip_speed_missing_reason()`.

### Store the replay motion of the bodies

Upgrade to revision `0021_clip_body_motion`. `body-motion` reads the pinned
SceneResult v5 archives and stores one `body_motion.v1` row per clip in
`clip_body_motions`. `match-build` runs it after `identity` in every mode.

```bash
.venv/bin/python -m src.tennis_scene.analytics body-motion \
  --match-directory "$match" --manifest-sha256 "$manifest" \
  --owner-team "$OWNER_TEAM_ID" --ingest-run "$INGEST_RUN_ID"
```

A row holds what a skinned SMPL body needs to repeat the scene: the pelvis
position in the court, the pelvis rotation in the court, 21 joint rotations,
the mask of frames with a placed body, and the triangulated ball. `tracks_json`
adds each track's placement scale and bone offsets, which come from the SMPL-X
model at `--body-model` (the one GVHMR reads). Both are null for a track that
the scene placed on no frame. No shape coefficient, mesh or model weight is stored.
The values are the ones the scene renderer uses, rounded to 1 mm for the
pelvis, 2 mm for the ball and 1/4096 rad for rotations.

The [block layout](body_motion.py) is the wire format of the Web API, so a
point or a shot is cut without reading an archive. `motion_sha256` covers the
uncompressed block, and a repeated extraction must match it. Motion is not a
statistics input. It is left out of `export` and `query`, which list readable
records. A clip of 700 frames takes about 150 KB.

### Use S4 line calls in GT rates

Pass `metrics generate --mode gt --geometry-line-call-reference` with the normal match, manifest and identity arguments. The selected `line_call` sources must include `geometry`. This choice is stored as `filters.input_policy.geometry_line_call_reference` and enters the generation digest. The geometry source applies to five rates. [Confirmation policies](statistics_confirmation.py)

| Rate | Eligible geometric evidence |
|---|---|
| `conditional.landing_out_rate` | An observed first landing with a decisive in or out subtype for the applicable service box or opponent half. Both outcomes use the same line rule. |
| `serve.first_in_rate` | A decisive service-box call on the independently numbered first attempt. |
| `serve.first_point_win_rate` | The same call identifies first serves that started play. The score ledger supplies the point winner. |
| `shot.terminal_error_rate` | An observed first landing gives the in or out result of a non-serve contact. |
| `conditional.shot_error_rate` | The applicable observed landing gives the in or out result in the selected role and bin. A serve must have an independently established attempt number. |

The normal route order chooses independently reviewed decisions first, then a decisive S4 call before outcome-dependent sources. S4 requires an observed landing and evidence for the relevant landing region. Uncertain, estimated or conflicting geometric calls supply no result. A confirmed second-serve opportunity holds a conflicting S4 in call on the first attempt. An eligible scalar that uses S4 is `reference`. One-sided evidence still supplies exclusions for the existing bounds. For the first-serve and shot-error rates, otherwise eligible contacts with no observed landing and no other decision enter the bounds as `geometry_landing_outcome_dependent_missing`. This covers non-landing failures and missing tracking coverage. The landing-out rate uses the observed landing population defined for that metric. Read `filters.confirmation_evidence.geometry_line_calls` for the result and S4 IDs by unit. The `*_support_shot_geometry_ids` groups link to `shot_geometry_features` in the evidence command.

An ace needs receiver-contact coverage, a double fault needs the resolved sequence of both attempts, and return-in-play needs both legal serve opportunities and coverage of returns or their absence. Second-serve win rate uses the established occurrence of a second-serve opportunity. Those rates retain their existing evidence routes. S4 crossing geometry describes where the trajectory crossed the net plane. A verified net stop can still contribute through its original evidence route.

With the option, the generation JSON includes `geometry_line_call_comparison`. It counts each eligible physical contact once per reference source category. Multiple labels with the same call support a single comparison. Contradictory labels in a category are recorded once as `label_conflict` and listed separately from agreements and disagreements. `in_out_disagreement` counts opposite outcomes. A confirmed second-serve opportunity also supplies evidence against a geometric first-serve in call. The report lists these cases with their second-attempt IDs. Each disagreement retains all references in its category, with clip, frame, event, S4 rows and label provenance.

`outcome-gt line-calls` (`geometry_line_call_eval.v2`) reports each reference source separately:

- `gt_terminal_out`: the GT out deciding contact.
- `gt_terminal_in`: the unreturned deciding contact.
- `gt_serve`: GT serve results.
- `returned_in`: an opponent return after a first bounce, established by the adopted event order and coverage. `returned_contact_order` counts bounced replies, pre-bounce replies and unresolved order separately. A missing S4 row or an S4 interception flag counts as a missing call for an eligible reference.

For each source it gives the confusion matrix, out precision, recall and F1 among decisive calls, coverage, counts by split and detail, and errors by `|line_margin_m|` band. Scores with a zero denominator are null. Pooled scores compare GT terminal out with GT terminal in, GT terminal out with returned-in, and GT serve faults with GT serve ins. The report also compares returned-in landings with other observed landings and lists every observed landing by margin band. GT out references exist only for terminal shots and serve faults, so near-line accuracy for rally shots needs a separate landing reference.

## Compare input conditions on a match

Run `python -m src.tennis_scene.analytics.comparison --help` for the evaluation command.
Prepare GT, Hybrid and oracle-boundary Auto contexts from the same match.
Hybrid uses annotated contacts, the confirmed ledger and automatic links.
Auto uses the same automatic links with explicit match settings.
The comparison holds the ball trajectory fixed, checks the selected outcome GT
in GT and Hybrid and uses the independent hitter labels under `evaluation/`.

The main table uses the intersection by metric, subject, filters and bin version for the 31 statistics. It includes the geometry line-call diagnostic separately. Each cell retains its value or interval, status, estimate kind, counts, reasons and confirmation evidence, including the source counts and IDs of units that adopted an AI draft. The companion table gives the scopes where each non-common cell exists and why other scopes omitted it. Player and pair labels use one identity assignment from train. Component scores hold the thresholds fixed and report train, val and test. Same-kind contacts match within two frames of the annotation in the same clip, with at most one match per contact.

Substitutions use read-only evaluation policies. Each case selects one event stream. The common hitter and geometry producers use that stream, and the point state machine replays its annotated-input path when annotations are selected. S3 maps the inferred sides using the selected identity and team intervals. The P0 score solver uses the selected point results and the initial match settings. A confirmed score ledger requires its confirmed point results, so the forward path replaces the ledger first and the reverse path restores it last. Pairwise changes use the cells shared by adjacent steps. The report also records each added or removed cell and its reason. Confirmed line evidence binds only to matched contacts. The geometry diagnostic keeps its reference estimate and the confirmation table still governs all rate denominators.

The hitter substitution uses only test shots with a visual label and a matched shot in both streams. It swaps the visual and rule hitters in each direction while holding the contacts, S3 identity intervals, point results and score fixed within that direction. It reports per-player and per-pair shot counts and terminal error rates using the existing confirmation rules.

Pass a second Auto context with `--observed-context` for results on the same fixed clips with inferred point boundaries. The evaluation uses the inferred point containing the reference opening serve, or the reference terminal frame when the opening serve is missing.

## Tests

```bash
.venv/bin/python -m pytest -n 0 tests/unit/tennis_scene/analytics
CI_REQUIRE_POSTGRES=1 .venv/bin/python -m pytest -n 0 -m postgres tests/integration/tennis_scene/analytics
```

The unit tests run in the pull request CI. The PostgreSQL tests create and remove an isolated schema per case in the configured database, using a role with schema creation privileges. With no `DATABASE_URL` they report a skip locally. The pull request CI does not run them: the [weekly audit](../../../tests/README.md#ci-外の試験の監査) does, on `postgres:17` and with `CI_REQUIRE_POSTGRES=1`, so a missing connection configuration fails.
