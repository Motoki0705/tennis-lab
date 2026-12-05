# Point outcomes and score reconstruction

This baseline takes the pinned Meiji multiview-v4 release, its clip-local court coordinates and the Clip Studio match settings. It emits a point outcome in court coordinates and an estimated score chain for each anchor policy. The evaluation joins these outputs to the confirmed Clip Studio ledger and, when supplied, to the separately frozen point outcome labels.

## Match sequence benchmark with detailed annotations

The offline `detailed_annotations` condition takes the Meiji V6 adopted contact labels, frame uncertainties, annotation coverage, ball trajectory and detached `match_default` player links. Inference reads the sparse annotation components and the scene assembly. The V6 scene export and its human identity metadata stay unopened. The S3 court pair assignments connect opening and terminal court sides to team candidates. The annotation adapter passes contact labels into the C3 state machine. The C4 score prefix uses the C12 match state, branches over unresolved winners, and stops when a missing or contradictory observation makes the scored point uncertain. Later observations can prune edges inside the accepted prefix.

The service call requires coverage of the full annotated contact window. When the service call is unresolved, the first bounce and the receiving shot can document continued play. The point evidence retains those contact IDs and the reason that holds the serve result and the dependent winner and terminal cause.

Run from the repository root. `--opening unknown` starts the match at 0–0 with both serving-team and court-end hypotheses. `--opening c2` applies the separate opening prior that A served from +Y. `--boundaries observed` searches for points within the supplied clips. `--boundaries oracle_clip` supplies one point per clip as a separate diagnostic.

```bash
.venv/bin/python -m src.tennis_scene.analytics.point_outcome.sequence \
  --boundaries observed --opening unknown
```

To evaluate another estimator, pass a callable taking `MatchInput` and returning `MatchPrediction` to `evaluate_sequence`. Return one clip prediction per input clip, including empty clips, and retain candidate edges with their before and after states. The evaluator reads the reference callback after inference. A point matches the segment containing its reference opening frame, or its reference terminal frame when the opening is missing. Serve attempts are paired one to one across all segments in the clip, nearest first within 0.425 s, as in C3. The evaluator counts connected score paths and computes the same metrics for the full match and the original splits. The [V6 run record](../../../../knowledge/runs/run-meiji-v6-annotated-sequence/README.md) documents reference provenance and the results.

### Joint match sequence comparison

`sequence.joint.build_graph` combines the annotated observations and C16 player candidates in a sparse lattice of legal C12 states. `sequence.lattice.reachability` returns the minimum-rejection prefixes and the candidates connected across the match. `sequence.joint_evaluation.score_candidates` projects a clip and frame to candidate facts, score bounds and confirmation status. `weighted_paths` returns a best path and arc weights for the connected support. The Meiji evaluation uses the published clip sequence as a continuous match and treats unobserved points within reported observation gaps as hypotheses. See the fixed inputs, commands and adoption decision in the [comparison record](../../../../knowledge/runs/run-i3353-match-sequence/README.md).

### Whole-match confirmation evaluation

The confirmation evaluator names the first serving team A and passes that initial state to the match DP. The first clip's observed opening serve determines A's starting court end. If the opening or its end is unobserved, the evaluator keeps both possible ends and reports the reason. Select `unconstrained` to accept any final score or `match_complete` to require a legal match-ending state after the final point. Both modes use the same C12 rules and the same observations.

For footage segmented by point, explicitly pass `--clip-policy one_point_per_clip` to require one scored transition per clip. The lattice keeps the original non-scoring intervals and their costs. When the policy admits no complete path, the evaluator holds all point facts with `one_point_per_clip_infeasible`. The retained count and score inclusion are zero, and the required score path is absent. The default policy is `variable_points`.

The evaluator infers the full 69-clip match for each input and scores the requested splits after inference. Supply the frozen C16 `match-default.json`, a terminal-cause reference and its SHA-256. The `evaluate` command writes JSON to stdout.

```bash
.venv/bin/python -m src.tennis_scene.analytics.point_outcome.sequence.confirmation evaluate \
  --terminal-mode unconstrained --terminal-mode match_complete \
  --split train --split val --candidate baseline \
  --players "$c16_candidates" \
  --terminal-reference "$terminal_reference" --terminal-reference-sha256 "$terminal_sha256" \
  > "$report"
```

M1–M3 count correct confirmations on the original observations. `terminal_cause_reference` gives the reference digest, the whole-match M3 population and the exclusions in the requested splits. A reviewed reference also reports `M3_v1` against the original labels for the same control predictions. [Reviewed reference](../../../../knowledge/runs/run-i3494-terminal-cause-gt-v2/README.md)

M4 records unchanged winner-team confirmations for each C23 condition and seed, with winner-end retention as a diagnostic. B5 uses the original observations as its control. E4 uses the unshifted C23 contact alignment. A split with zero control confirmations has an undefined retention rate. Inference and scoring each use a fresh process per condition. Peak RSS is the larger of the two process peaks. The 120-second budget uses the sum of the elapsed times from launch to exit for both processes. The report's top-level `resources` records the batch's shared observation and reference load times.

Use `compare --baseline "$baseline_report" --candidate "$candidate_report"` on reports with the same pins and splits and both modes. It reports changes per split, including any lost correct points for M1–M3, and tests M4 across the three seeds at each degradation level. The complete-match mode requires at least one improved main metric and noninferiority on the remaining metrics. The unconstrained mode requires noninferiority on every main metric. The secondary checks report excess wrong confirmations, missing reference scores, disconnected reference transitions and resource overruns. In both modes, each condition must have a single path through all requested reference transitions. That path can traverse the unrequested clips freely.

Scoring `--split test` requires `--preregistration` with JSON fields `schema_version` (`1`), `candidate` (the exact `--candidate` value), `commit` (the full checked-out commit SHA) and `adoption_rule` (`match-sequence-confirmation.v1`). Request both modes together to score them in one registered batch.

### Experimental bounds for missing soft-tennis ball positions

`build_graph(flight_error_m=...)` enables bounds for detailed contacts. Two measured anchors support a gravitational secant. At time `t` from the first anchor, with anchor separation `T` and measurement error `ε`, the radius is `ε (|1 - t/T| + |t/T|) + A |t(t - T)| / 2`. Between the anchors this is `ε + A t(T - t) / 2`. One-sided extrapolation uses the two closest measurements on the available side and widens both terms with distance. The check encloses the continuous flight between frames.

The experiment fixes `A = 800 m/s²` before fitting. At an assumed maximum relative airspeed of 70 m/s, air density of 1.3 kg/m³, mass of 30 g and frontal area `π (0.037 m)²`, drag with `Cd ≤ 1.0` and Magnus force with `|Cl| ≤ 0.6` give about 457 and 274 m/s² respectively. We add their magnitudes and round up. The ball's diameter and the wind-tunnel measurements inform these assumptions. The tunnel tested up to 30 m/s and reported lift in both directions. The assumed caps extend beyond that measured range. [Kenko official ball catalog](https://nagase-kenko.com/products/PDF/2024_GeneralCatalog.pdf#page=10) · [Miyagawa et al., FLUCOME 2019](https://flucome2019.unina.it/web/papers/ID93.pdf)

Certification requires annotation coverage and avoids contact windows, including their one-frame guard, and trajectories that might reach the ground or net. With interval timing, the guarded windows include the remeasured time's uncertainty or the full unresolved proposal window. Landing line calls still require a measured contact window. The flight bounds can support the links to a measured landing, own-half landing, net stop, serve-volley crossing, or second bounce without a return. The net contact itself, opening service contact, and continuity between service attempts require measurements.

Excluded source contacts can interrupt free flight. Their annotation times lack a stated uncertainty, so a gap whose anchor span overlaps the interval between the surrounding adopted contacts is withheld. A clip edge supplies a missing end of this interval. Even an overlap at a measured anchor counts as possible contact. The point rule consumes the adopted events.

Run `python -m src.tennis_scene.analytics.point_outcome.sequence.flight_gap_diagnostics <meiji-root>` to calibrate on train. It predicts each measured target from six neighboring measurements in the same flight using a quadratic fit. It resamples entire clips 2,000 times and rounds the upper 95th percentile of the bootstrapped 99th-percentile residual up to the next centimeter. Pass the resulting `--measurement-error-m` to the same command to measure B5 containment in train. The reference for containment is the pre-deletion reconstruction. The error bound is an empirical estimate for this release.

Use `flight_gap_replay` with `--calibration` and `--b5-only` to replay the undegraded control and B5 at 0.1%, 0.25% and 1%. Supply `--error-scale 1.5` to widen the calibrated measurement allowance by 50% for sensitivity analysis.

For the combined experiment, pass `--meiji-train-flight-bounds` before `evaluate` to use the published 0.12 m flight allowance and `--clip-policy one_point_per_clip` after `evaluate`. Contact timing resolves the observed intervals before the clip policy is applied. The service-line allowance applies to measured landings with continuous measurements through the receiving shot. For ablations, omit `--meiji-train-flight-bounds`, choose `--clip-policy variable_points`, add `--no-detailed-service-line`, or add `--no-contact-timing`. The report records the effective settings. Add `--point-status` for train fact statuses and hold reasons. Use `--combined-stress` for a separate report covering B5 at 1% and E4 at ±3 and ±4 frames.

## Inputs and rule evidence

- `oracle_v4` feeds the adopted V4 contact types, time windows, court sides and statuses into S4 geometry. Out-of-point and excluded contacts bound the usable flight. A unique, gapless 3D rule contact within the annotation window can corroborate a probable contact. Measured shot and bounce candidates narrow the spatial check to their intersection with the annotation window and a one-frame guard. The output retains the original V4 event ID and time.
- `auto_events` runs the existing V3 three-class CPU rule (`ball_events.analyze_ball_events`) at its default settings on V4 ball positions, roots and wrists. Its coverage comes from the detector. It assigns contact sides using S2 hitter evidence or a player-supported ball position away from the net. A serve candidate travels toward the net from within 1.75 m inside the baseline at a height of at least 0.25 m. Following a supported service fault or let, a same-side restart can skip intervening dead-ball contacts. The restart candidate needs at least 0.85 s after the outcome, incoming horizontal speed at most 8 m/s, and a low contact up to 0.65 m or an overhead contact at least 1.5 m high.
- Both modes read SHA-256-checked assembly arrays. The reader verifies that their declarations match the V4 event component. The evaluation's ledger join validates the sparse V4 component columns and their references. The ingest CLI still checks the full scene exports.
- Rules track the serve number, replay index, `in/fault/let/unknown` and the physical fault cause. A let keeps the serve number. A probable service let can use measured slowdown at the profile's tape height, an observed legal bounce and a same-side replay. A missed opening leaves the number unresolved. A first fault alone leaves the point unresolved. A same-side restart needs continuous observation from the outcome of the previous attempt. Adopted out-of-point observations and V4 exclusions explicitly labelled out of point in the source annotation can occur between attempts. An unresolved contact or tracking gap yields `serve_restart_unknown_contact` or `serve_restart_tracking_gap` before the attempt number or replay index advances.
- With a coarse automatic net candidate, a covered bounce after contact provides stop evidence when the ball stays on the hitter's half or within 0.36 m beyond the net plane. A net-in can continue play. An observed first bounce on the hitter's half establishes failure to clear when the full flight stays outside the net neighborhood on that half. Later net passage can belong to the flight after the bounce.
- S4 supplies the line bounds for the first landing. The 0.15 m guard applies to every credible landing sample, including a one-frame guard for an automatic bounce. When all samples miss the box, the service can be a fault even if precise fault direction is uncertain. For a rally out with ambiguous direction, the winner and terminal event are available with a separate cause hold reason. Two covered bounces after a legal landing can establish an unreturned ball, with the second bounce giving the terminal time. A later live contact that conflicts with a proven terminal landing holds the point with `terminal_landing_followed_by_contact`. An unassigned later automatic contact leaves a positively established terminal landing available. A tracking gap holds rally continuation with `tracking_gap`. A rally followed by another serve in the same clip remains ambiguous.
- An annotated receiving volley can establish a violation when it occurs before the first service bounce, follows a supported crossing and has no preceding net contact evidence. A confirmed service net touch before that volley counts as a let. An unresolved touch holds the point with `serve_volley_net_contact_unresolved`.
- The point outcome includes evidence event IDs, the deciding contact and terminal event (clip frame and seconds), winner side as ±Y, terminal cause, and confidence. The confidence is `high` for certain oracle terminal contacts and `low` for automatic or corroborated probable terminal contacts. Holds identify insufficient evidence, gaps or unresolved point scope.

## Score chain

The scoring projections use the shared [competition rules and match state
contract](../../../utils/README.md#tennis-match-rules).

`reconstruct_scores` consumes a chronological sequence of point rows with an explicit status, a team winner or a court-side winner, and optional confirmed anchors. It reuses Clip Studio's score position and the soft and hard tennis scoring rules. An anchor carries the before count and the serving team. Each estimate contains before/after scores, serving team, winner team, which court side is A, game/match boundaries and anchor use or a hold reason.

A court-side winner maps to A/B using the observed serve side and the serving team calculated from the current score. Court orientation is clip-local. An independently supplied A side or serving team can reveal a contradiction. The Meiji baseline has no independent orientation input, so its inferred team can change when score drift changes the predicted server. The reference server is used by the specified anchors and for evaluation.

- `P0` uses the initial anchor.
- `P1` also supplies a confirmed before count at every game start.
- `P2` supplies a confirmed before count at the next point after a stop. Further point anchors are offered while the chain is stopped.
- A suspected gap, multiple points, unresolved winner or mapping, contradiction, or point after predicted match completion stops advancement. At the stopping point the incoming score can still be present. Future counts require a policy-approved anchor. Non-point clips pass through without advancement. Shared match keys advance once, using the first clip in source order. Completing a match requires the opening anchor, a continuous ledger and a terminal count.

## Evaluation

From the repository root:

```bash
meiji=data/tennis_multiview/processed/meiji_4cam
benchmark="$meiji/benchmarks/multiview-v4"
mkdir -p outputs/point-outcome

.venv/bin/python -m src.tennis_scene.analytics.point_outcome auto-events \
  --benchmark "$benchmark" > outputs/point-outcome/auto-events.json

.venv/bin/python -m src.tennis_scene.analytics.point_outcome evaluate \
  --benchmark "$benchmark" --projects "$meiji/projects.json" \
  --scope development \
  --rows-csv outputs/point-outcome/development.csv \
  > outputs/point-outcome/development.json
```

The first command exports 69 raw automatic event streams with coverage, assembly hashes, settings and a code commit. Evaluation runs the same event detector on the selected clips. Its report includes per-clip input hashes and keeps prediction, reference and A/B chain results in separate fields. Readiness of a point is measured independently of the chain. The CSV contains one row per selected clip, including evidence and error types.

Development scope evaluates train and validation. Omitted test points act as chronological gaps in the score chain. After freezing the rule commit, run once with `--scope full --terminal-gt "$meiji/point_outcome_gt/terminal_cause_gt.v1.json"` and use a new CSV destination. The CLI uses the frozen Meiji digest. An explicit `--terminal-gt-sha256` must match it. Full scope runs each chain over the chronological match and groups those same results by the fixed train/val/test split and overall. `--mode oracle_v4` or `--mode auto_events` selects one mode for diagnosis. The loader validates the digest, manifest/projects pins, one row per clip, score identity, terminal evidence, timebase and review provenance. The report retains the input event streams to support error analysis from the same evaluation.

(A) supplies confirmed point winners. (B) uses each mode's predicted court-side winners. Both apply the same anchor policies. For the provisional winner-side metric the confirmed winner and serving team from projects map using the oracle serve annotation. The frozen labels supply the reference winner side, cause and terminal time for the full evaluation. Accuracy reports the decided and full reference denominators. Held predictions count as false negatives for known cause labels. Cause F1 excludes unknown GT causes and its macro mean uses labels with GT support in the group. Terminal time errors report absolute median, 90th percentile and maximum in frames and seconds where both prediction and reference are present. Point outcome metrics are also reported for the high-confidence GT subset. The score report uses the full chronology and includes exact before/after accuracy, boundary precision/recall, runs of wrong emitted or non-exact after states, recovery attempts and their exact-after rate.

### Stored Auto predictions

Production Auto ingest stores the rule points itself (see [Infer points from the rule stream](../README.md#infer-points-from-the-rule-stream)). `evaluate-stored` scores what one Auto ingest persisted, without rerunning inference:

```bash
.venv/bin/python -m src.tennis_scene.analytics.point_outcome evaluate-stored \
  --benchmark "$benchmark" --projects "$meiji/projects.json" \
  --terminal-gt "$meiji/point_outcome_gt/terminal_cause_gt.v1.json" \
  --serve-observations "$meiji/point_outcome_gt/observations_v1/serves.tsv" \
  --ingest-run <auto run id> --owner-team <id> > outputs/point-outcome/stored.json
```

The evaluator reads the GT-free scope with the statistics export and checks it against the Auto input policy. It rebuilds each prediction's outcome from its columns and evidence and checks that the stored serve attempts match it. The references come from the V4 release named by the frozen GT, so the Auto clips must have the same clip IDs, frame counts, rates and splits. Outcome eligibility matches the evaluation above. Every report groups the results by train, val, test and overall.

- Both boundary modes use the same winner, terminal cause and terminal time metrics. Oracle clip evaluation also reports the (A)/(B) score chains for comparison with the original benchmark.
- Serve attempts are paired with the GT attempts one to one, nearest first. The matching tolerance is 0.425 s. The report gives recall, precision, frame errors, serve number, `in/fault/let` and fault cause. An unmatched reference attempt counts as undecided. Supply the pinned `--serve-observations` file to report per-attempt evidence and split serve-result accuracy by the C1 evidence basis.
- For boundaries, the report gives the number of points per clip, merged points and the first-serve frame error of the primary point. It also gives whether that point contains the GT terminal frame. The primary point is the clip's only point under oracle boundaries. Under observed boundaries, it is the point that contains the first GT serve, or the GT terminal frame when the GT has no serve.
- Server and winner teams name the first stage that went wrong: `side_undecided`, `side_wrong`, `team_unresolved:<reason>` or `pair_mapping_wrong`, where the side is right but the A/B pair is not. The reference server side is the court side of the first GT serve.

## PostgreSQL

Upgrade the database and ingest S1 using the [analytics README](../README.md). Add `--ingest-run <id> --owner-team <id>` to the evaluation command to store (B). The writer checks the ingest pins and clip/point keys. It writes `point_outcome_predictions` and `point_score_predictions` in one transaction, recording estimator version, mode, input hash and source settings. Score rows identify the point prediction and anchor policy. Replaying the same inputs returns the existing rows. Conflicting evidence under the same pins fails.

The existing `analytics query` and scoped `analytics export` include both tables. Join the database clip ID and `point_key` to `points` and use `match_point_key` across clips. Manual point rows retain their own values and provenance.
