# Point outcomes and score reconstruction

This baseline takes the pinned Meiji multiview-v4 release, its clip-local court coordinates and the Clip Studio match settings. It emits a point outcome in court coordinates and an estimated score chain for each anchor policy. The evaluation joins these outputs to the confirmed Clip Studio ledger and, when supplied, to the separately frozen point outcome labels.

## Inputs and rule evidence

- `oracle_v4` feeds the adopted V4 contact types, time windows, court sides and statuses into S4 geometry. Out-of-point and excluded contacts bound the usable flight. A rally followed by a new serve in the same clip is held as ambiguous.
- `auto_events` runs the existing V3 three-class CPU rule (`ball_events.analyze_ball_events`) at its default settings on V4 ball positions, roots and wrists. Its coverage comes from the detector. It assigns contact sides using S2 hitter evidence or a player-supported ball position away from the net. A serve candidate originates near the baseline, above 0.35 m and traveling toward the net. A same-side retry candidate also needs a gap of at least 0.85 s and no intervening reply.
- Both modes read SHA-256-checked assembly arrays. The reader verifies that their declarations match the V4 event component. The evaluation's ledger join validates the sparse V4 component columns and their references. The ingest CLI still checks the full scene exports.
- Rules track the serve number, replay index, `in/fault/let/unknown` and the physical fault cause. A let keeps the serve number. A missed opening leaves the number unresolved. A first fault alone leaves the point unresolved. A recorded reply after a serve with unresolved landing geometry can establish that play continued when the contacts are covered, ordered and on opposing sides.
- A rally net fault requires a supported stopped net contact. With a coarse automatic net candidate, a covered subsequent bounce on the hitter's half provides positive stop evidence. A net-in can continue play. S4 determines the out direction at the first bounce, with a 0.15 m guard around the line call. Two covered bounces after a legal landing can establish an unreturned ball. The second bounce supplies its terminal time. The other supported violation is an explicitly annotated volley by the receiver before the served ball bounces and after a supported net crossing. Cases with uncertain terminal evidence, track gaps or a clip ending before a decisive event get a hold reason.
- The point outcome includes evidence event IDs, the deciding contact and the terminal event (clip frame and seconds), winner side as ±Y, terminal cause, and a confidence category. Points with a winner use `high` for supported oracle evidence and `low` for automatic events. These categories identify the evidence source.

## Score chain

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

Development scope evaluates train and validation. Omitted test points act as chronological gaps in the score chain. After freezing the rule commit, run once with `--scope full --terminal-gt <reviewed-v1.json> --terminal-gt-sha256 <reviewed-hash>` and use a new CSV destination. Full scope runs each chain over the chronological match and groups those same results by the fixed train/val/test split and overall. `--mode oracle_v4` or `--mode auto_events` selects one mode for diagnosis. The loader validates the exact reviewed digest, manifest/projects pins, one row per clip, score identity, terminal evidence/timebase and review provenance.

(A) supplies confirmed point winners. (B) uses each mode's predicted court-side winners. Both apply the same anchor policies. For the provisional winner-side metric the confirmed winner and serving team from projects map using the oracle serve annotation. The frozen labels supply the independent winner side, cause and terminal time for the full evaluation. Accuracy reports the decided and full reference denominators. Held predictions count as false negatives for known cause labels. Unknown GT cause rows are excluded from cause F1. Terminal time errors use paired predictions and references. The score report includes exact before/after accuracy, boundary precision/recall, runs of wrong emitted or non-exact after states, recovery attempts and their exact-after rate.

## PostgreSQL

Upgrade the database and ingest S1 using the [analytics README](../README.md). Add `--ingest-run <id> --owner-team <id>` to the evaluation command to store (B). The writer checks the ingest pins and clip/point keys. It writes `point_outcome_predictions` and `point_score_predictions` in one transaction, recording estimator version, mode, input hash and source settings. Score rows identify the point prediction and anchor policy. Replaying the same inputs returns the existing rows. Conflicting evidence under the same pins fails.

The existing `analytics query` and scoped `analytics export` include both tables. Join the database clip ID and `point_key` to `points` and use `match_point_key` across clips. Manual point rows retain their own values and provenance.
