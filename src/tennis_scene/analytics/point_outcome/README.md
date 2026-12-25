# Point outcomes and score reconstruction

This baseline uses the adopted reconstruction and the match settings. It emits a point outcome in court coordinates and an estimated score chain for each anchor policy. The evaluation joins these outputs to the confirmed Human Annotation ledger and, when supplied, to the separately frozen point outcome labels.

## Match sequence benchmark with detailed annotations

The offline `detailed_annotations` condition takes the adopted contact labels, frame uncertainties, annotation coverage, ball trajectory and automatic player links. Inference reads the sparse annotation components and the scene assembly. The inference inputs come from reconstruction components and automatic identity sidecars. Reference identities and scores are used during evaluation. The S3 court pair assignments connect opening and terminal court sides to team candidates. The annotation adapter passes contact labels into the C3 state machine. The C4 score prefix uses the C12 match state, branches over unresolved winners, and stops when a missing or contradictory observation makes the scored point uncertain. Later observations can prune edges inside the accepted prefix.

The service call uses the measured samples in the contact window. The same samples show the side of the service box when no fit of the contact is accepted, for example because the previous ball was in view until the serve. All of them must then lie farther from the centre than the residual at which a fit is rejected. Under `bounded_single_point`, a supported same-side retry can establish a non-scoring trial. A legal two-bounce ending or an opposing return label that could belong to the earlier play prevents that interpretation. The rule keeps an unresolved prior call and any dependent attempt number open. An annotated in call first encountered on the recovered replay stays open as a separate serve fact. Tracking gaps after a confirmed fault or let can occur on a dead ball. For an annotated retry after a fault, a documented old-ball interval can overlap the leading edge of the serve window. The nominal frame and the remaining window must have measured coverage, and both serves must be attributed to the same player.

A covered return after a line-uncertain serve supports the live-rally explanation. The rule keeps the fault explanation when another scored serve could be hidden, including at an unadopted serve candidate, or when this serve could already be the second. Each field is confirmed when the surviving explanations agree on its value. The decision evidence records the signed line margin, the service and terminal observations and the unresolved condition. Path weights rank held outcomes on the minimum-rejection support. When equally weighted paths disagree, the affected prediction remains open.

In a bounded clip, including Auto with `oracle_clip`, a legal landing and a tail with no possible return establish an unreturned ball. If a second bounce was never observed, the landing supports the outcome and the terminal time stays open. An uncovered tail needs measured 3D and continuous motion or clearance from every player. The tail ends with the footage that the views of the ball have in common: on a corrected camera clock, the last few frames of a clip can lie after the footage of a view, and no ball can be triangulated there. A ball lost before that end stays a gap. An excluded shot candidate can hold the outcome even in covered frames. The motion check inspects the last frame with samples on both sides, including horizontal reversals within the position residual guard. Auto keeps ranked terminal-cause hypotheses in the fact ledger with point-rule provenance.

Run from the repository root. `--opening unknown` starts the match at 0–0 with both serving-team and court-end hypotheses. `--opening c2` applies the separate opening prior that A served from +Y. `--boundaries observed` searches for points within the supplied clips. `--boundaries oracle_clip` supplies one point per clip as a separate diagnostic.

```bash
.venv/bin/python -m src.tennis_scene.analytics.point_outcome.sequence \
  --match-directory "$match" --boundaries observed --opening unknown
```

To evaluate another estimator, pass a callable taking `MatchInput` and returning `MatchPrediction` to `evaluate_sequence`. Return one clip prediction per input clip, including empty clips, and retain candidate edges with their before and after states. The evaluator reads the reference callback after inference. A point matches the segment containing its reference opening frame, or its reference terminal frame when the opening is missing. Serve attempts are paired one to one across all segments in the clip, nearest first within 0.425 s, as in C3. The evaluator counts connected score paths and computes the same metrics for the full match and the original splits. The [annotated sequence run record](../../../../knowledge/runs/run-meiji-v6-annotated-sequence/README.md) documents reference provenance and the results.

### Joint match sequence comparison

`sequence.joint.build_graph` combines the annotated observations and C16 player candidates in a sparse lattice of legal C12 states. `sequence.lattice.reachability` returns the minimum-rejection prefixes and the candidates connected across the match. `sequence.joint_evaluation.score_candidates` projects a clip and frame to candidate facts, score bounds and confirmation status. `weighted_paths` returns a best path and arc weights for the connected support. The Meiji evaluation uses the published clip sequence as a continuous match and treats unobserved points within reported observation gaps as hypotheses. See the fixed inputs, commands and adoption decision in the [comparison record](../../../../knowledge/runs/run-i3353-match-sequence/README.md).

### Whole-match confirmation evaluation

The confirmation evaluator names the first serving team A and passes that initial state to the match DP. The first clip's observed opening serve determines A's starting court end. If the opening or its end is unobserved, the evaluator keeps both possible ends and reports the reason. Select `unconstrained` to accept any final score or `match_complete` to require a legal match-ending state after the final point. Both modes use the same C12 rules and the same observations.

Choose `--sequence-rules bounded_single_point` for labeled soft-tennis footage with one point per clip. The DP constrains each clip to one scored transition. It holds the match with `one_point_per_clip_infeasible` if no path satisfies that constraint and the selected terminal mode. The rules bound free flight over 3D gaps, hold gaps that could contain an excluded contact, resolve contact times from measured 3D, and check measured service landings against the clearance for the service box. The evaluator reports the selected settings and per-point scoring status. The C18–C23 reproduction scripts use the `legacy` rules with variable points per clip.

The evaluator infers the full match and scores the requested splits after inference. Supply the match directory and the composed terminal reference SHA-256. The `evaluate` command writes JSON to stdout.

```bash
.venv/bin/python -m src.tennis_scene.analytics.point_outcome.sequence.confirmation evaluate \
  --terminal-mode unconstrained --terminal-mode match_complete \
  --sequence-rules bounded_single_point \
  --split train --split val --candidate E012 \
  --match-directory "$match" \
  --terminal-reference-sha256 "$terminal_sha256" \
  > "$report"
```

M1–M3 count correct confirmations on the original observations. `terminal_cause_reference` gives the reference digest, the whole-match M3 population and the exclusions in the requested splits. A reviewed reference also reports `M3_review_baseline` against the original labels for the same control predictions. [Reviewed reference](../../../../knowledge/runs/run-i3494-terminal-cause-gt-v2/README.md)

M4 records unchanged winner-team confirmations for each C23 condition and seed, with winner-end retention as a diagnostic. B5 uses the original observations as its control. E4 uses the unshifted C23 contact alignment. A split with zero control confirmations has an undefined retention rate. Inference and scoring each use a fresh process per condition. Peak RSS is the larger of the two process peaks. The 120-second budget uses the sum of the elapsed times from launch to exit for both processes. The report's top-level `resources` records the batch's shared observation and reference load times.

Use `compare --baseline "$baseline_report" --candidate "$candidate_report"` on reports with the same pins and splits and both modes. It reports changes per split, including any lost correct points for M1–M3, and tests M4 across the three seeds at each degradation level. The complete-match mode requires at least one improved main metric and noninferiority on the remaining metrics. The unconstrained mode requires noninferiority on every main metric. The secondary checks report excess wrong confirmations, missing reference scores, disconnected reference transitions and resource overruns. In both modes, each condition must have a single path through all requested reference transitions. That path can traverse the unrequested clips freely.

Scoring `--split test` requires `--preregistration` with JSON fields `schema_version` (`2`), `candidate` (the exact `--candidate` value), `commit` (the full checked-out commit SHA), `adoption_rule` (`match-sequence-confirmation.v1`), and `sequence_rules` (the exact `--sequence-rules` value). Request both modes together to score them in one registered batch.

## Inputs and rule evidence

- `annotation_oracle` feeds the adopted contact types, time windows, court sides and statuses into S4 geometry. Out-of-point and excluded contacts bound the usable flight. A unique, gapless 3D rule contact within the annotation window can corroborate a probable contact. Measured shot and bounce candidates narrow the spatial check to their intersection with the annotation window and a one-frame guard. The output retains the original annotated event ID and time.
- `auto_events` runs the existing V3 three-class CPU rule (`ball_events.analyze_ball_events`) at its default settings on reconstructed ball positions, roots and wrists. Its coverage comes from the detector. It assigns contact sides using S2 hitter evidence or a player-supported ball position away from the net. A serve candidate travels toward the net from within 1.75 m inside the baseline at a height of at least 0.25 m. Following a supported service fault or let, a same-side restart can skip intervening dead-ball contacts. The restart candidate needs at least 0.85 s after the outcome, incoming horizontal speed at most 8 m/s, and a low contact up to 0.65 m or an overhead contact at least 1.5 m high.
- Both modes read SHA-256-checked assembly arrays. The reader verifies that their declarations match the event annotation component. The evaluation's ledger join validates the sparse annotation component columns and their references. The ingest CLI still checks the full scene exports.
- Rules track the serve number, replay index, `in/fault/let/unknown` and the physical fault cause. A let keeps the serve number. A probable service let can use measured slowdown at the profile's tape height, an observed legal bounce and a same-side replay. A missed opening leaves the number unresolved. A first fault alone leaves the point unresolved. A same-side restart needs continuous observation from the outcome of the previous attempt. Adopted out-of-point observations and annotation exclusions explicitly labelled out of point in the source annotation can occur between attempts. An unresolved contact or tracking gap yields `serve_restart_unknown_contact` or `serve_restart_tracking_gap` before the attempt number or replay index advances.
- With a coarse automatic net candidate, a covered bounce after contact provides stop evidence when the ball stays on the hitter's half or within 0.36 m beyond the net plane. A net-in can continue play. An observed first bounce on the hitter's half establishes failure to clear when the full flight stays outside the net neighborhood on that half. Later net passage can belong to the flight after the bounce.
- The point rules compare observed 3D positions in the bounce timing window with the service box or receiving court. The 0.15 m guard applies to each credible landing sample. Flight bounds test whether a gap can be bridged and add a position error when supported. See the [landing evidence](evidence.py). When all samples miss the box, the service can be a fault even if precise fault direction is uncertain. For a rally out with ambiguous direction, the winner and terminal event are available with a separate cause hold reason. Two covered bounces after a legal landing can establish an unreturned ball, with the second bounce giving the terminal time. A later live contact that conflicts with a proven terminal landing holds the point with `terminal_landing_followed_by_contact`. An unassigned later automatic contact leaves a positively established terminal landing available. A tracking gap holds rally continuation with `tracking_gap`. A rally followed by another serve in the same clip remains ambiguous.
- An annotated receiving volley can establish a violation when it occurs before the first service bounce, follows a supported crossing and has no preceding net contact evidence. A confirmed service net touch before that volley counts as a let. An unresolved touch holds the point with `serve_volley_net_contact_unresolved`.
- The point outcome includes evidence event IDs, the deciding contact and terminal event (clip frame and seconds), winner side as ±Y, terminal cause, and confidence. The confidence is `high` for certain oracle terminal contacts and `low` for automatic or corroborated probable terminal contacts. Holds identify insufficient evidence, gaps or unresolved point scope.

## Score chain

The scoring projections use the shared [competition rules and match state
contract](../../../utils/README.md#tennis-match-rules).

`reconstruct_scores` consumes a chronological sequence of point rows with an explicit status, a team winner or a court-side winner, and optional confirmed anchors. It reuses Human Annotation's score position and the soft and hard tennis scoring rules. An anchor carries the before count and the serving team. Each estimate contains before/after scores, serving team, winner team, which court side is A, game/match boundaries and anchor use or a hold reason.

A court-side winner maps to A/B using the observed serve side and the serving team calculated from the current score. Court orientation is clip-local. An independently supplied A side or serving team can reveal a contradiction. The Meiji baseline has no independent orientation input, so its inferred team can change when score drift changes the predicted server. The reference server is used by the specified anchors and for evaluation.

- `P0` uses the initial anchor.
- `P1` also supplies a confirmed before count at every game start.
- `P2` supplies a confirmed before count at the next point after a stop. Further point anchors are offered while the chain is stopped.
- A suspected gap, multiple points, unresolved winner or mapping, contradiction, or point after predicted match completion stops advancement. At the stopping point the incoming score can still be present. Future counts require a policy-approved anchor. Non-point clips pass through without advancement. Shared match keys advance once, using the first clip in source order. Completing a match requires the opening anchor, a continuous ledger and a terminal count.

## Evaluation

From the repository root:

```bash
match="$PWD/data/tennis_multiview/matches/match_001"
mkdir -p outputs/point-outcome

.venv/bin/python -m src.tennis_scene.analytics.point_outcome auto-events \
  --match-directory "$match" > outputs/point-outcome/auto-events.json

.venv/bin/python -m src.tennis_scene.analytics.point_outcome evaluate \
  --match-directory "$match" \
  --scope development \
  --rows-csv outputs/point-outcome/development.csv \
  > outputs/point-outcome/development.json
```

The first command exports 69 raw automatic event streams with coverage, assembly hashes, settings and a code commit. Evaluation runs the same event detector on the selected clips. Its report includes per-clip input hashes and keeps prediction, reference and A/B chain results in separate fields. Readiness of a point is measured independently of the chain. The CSV contains one row per selected clip, including evidence and error types.

Development scope evaluates train and validation. Omitted test points act as chronological gaps in the score chain. After freezing the rule commit, run once with `--scope full` and use a new CSV destination. The CLI composes the match outcomes. An explicit `--terminal-gt-sha256` checks the resulting digest. Full scope runs each chain over the chronological match and groups those same results by the fixed train/val/test split and overall. `--mode annotation_oracle` or `--mode auto_events` selects one mode for diagnosis. The loader validates the digest, manifest/projects pins, one row per clip, score identity, terminal evidence, timebase and review provenance. The report retains the input event streams to support error analysis from the same evaluation.

(A) supplies confirmed point winners. (B) uses each mode's predicted court-side winners. Both apply the same anchor policies. For the provisional winner-side metric the confirmed winner and serving team from projects map using the oracle serve annotation. The frozen labels supply the reference winner side, cause and terminal time for the full evaluation. Accuracy reports the decided and full reference denominators. Held predictions count as false negatives for known cause labels. Cause F1 excludes unknown GT causes and its macro mean uses labels with GT support in the group. Terminal time errors report absolute median, 90th percentile and maximum in frames and seconds where both prediction and reference are present. Point outcome metrics are also reported for the high-confidence GT subset. The score report uses the full chronology and includes exact before/after accuracy, boundary precision/recall, runs of wrong emitted or non-exact after states, recovery attempts and their exact-after rate.

### Stored Auto predictions

Production Auto ingest stores the rule points itself (see [Infer points from the rule stream](../README.md#infer-points-from-the-rule-stream)). `evaluate-stored` scores what one Auto ingest persisted, without rerunning inference:

```bash
.venv/bin/python -m src.tennis_scene.analytics.point_outcome evaluate-stored \
  --match-directory "$match" \
  --ingest-run <auto run id> --owner-team <id> > outputs/point-outcome/stored.json
```

The evaluator reads the GT-free scope with the statistics export and checks it against the Auto input policy. It rebuilds each prediction's outcome from its columns and evidence and checks that the stored serve attempts match it. The reference and Auto clips must have the same clip IDs, timebases and splits. Outcome eligibility matches the evaluation above. Every report groups the results by train, val, test and overall.

- Both boundary modes use the same winner, terminal cause and terminal time metrics. Oracle clip evaluation also reports the (A)/(B) score chains for comparison with the original benchmark.
- Serve attempts are paired with the GT attempts one to one, nearest first. The matching tolerance is 0.425 s. The report gives recall, precision, frame errors, serve number, `in/fault/let` and fault cause. An unmatched reference attempt counts as undecided. The saved serve observations supply per-attempt evidence for serve-result accuracy by evidence basis.
- For boundaries, the report gives the number of points per clip, merged points and the first-serve frame error of the primary point. It also gives whether that point contains the GT terminal frame. The primary point is the clip's only point under oracle boundaries. Under observed boundaries, it is the point that contains the first GT serve, or the GT terminal frame when the GT has no serve.
- Server and winner teams name the first stage that went wrong: `side_undecided`, `side_wrong`, `team_unresolved:<reason>` or `pair_mapping_wrong`, where the side is right but the A/B pair is not. The reference server side is the court side of the first GT serve.

## PostgreSQL

Upgrade the database and ingest S1 using the [analytics README](../README.md). Add `--ingest-run <id> --owner-team <id>` to the evaluation command to store (B). The writer checks the ingest pins and clip/point keys. It writes `point_outcome_predictions` and `point_score_predictions` in one transaction, recording estimator version, mode, input hash and source settings. Score rows identify the point prediction and anchor policy. Replaying the same inputs returns the existing rows. Conflicting evidence under the same pins fails.

The existing `analytics query` and scoped `analytics export` include both tables. Join the database clip ID and `point_key` to `points` and use `match_point_key` across clips. Manual point rows retain their own values and provenance.
