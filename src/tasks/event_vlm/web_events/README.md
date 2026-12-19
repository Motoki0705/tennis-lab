# Web tennis contact events

This campaign uses the V4 event vocabulary and point boundaries to annotate retained
Web tennis clips. The hard-tennis guide adds single-camera observations and is
pinned with the V4 definitions in each campaign. [Guide v1](tennis-v4-guide.v1.md)

The unified annotation CLI connects ball positions and per-frame review to a detector
dataset and its training workflow. This task needs clip-level contact labels, a
blind second timeline, and adjudication. The separate entry point reuses the
preparation receipt reader, [Web dataset reader](../../ball_detection/data/datasets/README.md), video encoder, and shared
Codex runner. [Annotation CLI](../../annotation/README.md)

## Inventory and pilot

Use a read-only source root containing the processed ball annotations and preparation
receipts. Pass the Web dataset root to `--web-dataset`. Use `--expected-digest` to
require a particular dataset SHA-256. The inventory selects the processed annotations
under `annotated/processed/ball` and looks up each `chat_annotation/<clip_id>`.
It checks source and prepared video hashes, the original annotation SHA-256, native
dimensions, frame count, fps, time base, clip and source frame numbers and PTS,
and every target and context flag. The source annotation is kept for its hash.
The Web reader supplies review flags, notes, frame boundaries and native pixel
coordinates for `ball-hints.tsv` and detail sheets, including when the display
uses resized JPEGs. Clips from the same YouTube video share a split.

`web_event_inventory.v2` pins the dataset digest, Web clip IDs, JPEG shard hashes and
relative paths. Use a new output path for a changed inventory. Repeating the command
with identical bytes leaves the file intact. A different existing file is rejected.
Keep the inventory in a published
campaign unchanged because its release and review evidence pin those exact bytes.
A campaign checks its inventory on each run and refuses changes to its inputs.

If the prepared MP4 is present, its SHA-256 must match before inventory creation.
Evidence generation also checks the decoded timeline. If the MP4 has been removed,
the campaign records `web_jpeg` and copies all original JPEG bytes in presentation
order, verifying the shard SHA-256 as it goes. The inventory carries both native
and displayed dimensions.

```bash
source_root=/path/to/chat_annotation
web=/path/to/data/ball_detection/web
pilot=outputs/event_vlm/web-pilot

.venv/bin/python -m src.tasks.event_vlm.web_events \
  --source-root "$source_root" --web-dataset "$web" \
  inventory --output "$pilot/inventory.json"

tl local-jobs start --name web-events-pilot -- \
  .venv/bin/python -m src.tasks.event_vlm.web_events \
  --source-root "$source_root" --web-dataset "$web" \
  run --inventory "$pilot/inventory.json" --output "$pilot" \
  --version web-pilot --workers 4 --timeout-seconds 900 \
  --clip-id="$first_clip" --clip-id="$second_clip" --clip-id="$third_clip" \
  --clip-id="$fourth_clip"
```

Select the requested clip IDs from the inventory. The runner uses the default
`EVENT_VLM_CODEX_MODEL` and effort in `agents.conf`. Every pass starts a separate read-only
Codex session. The audit starts after the primary and receives the same visual
materials and guide. The adjudicator receives both complete reviews and their
alignment. A difference in matched frame, kind, subtype, status or frame uncertainty,
an unmatched contact or a difference in exclusion or coverage boundaries triggers
adjudication.
The review prompt batches overview, detail and native-resolution images to keep
individual tool turns bounded. The auditor checks the full clip, and the
adjudicator revisits disputed spans and boundaries.

For a full campaign, use `--all` with the pinned inventory and a fresh output
directory. The thread count is the maximum number of clips in flight, including
any clip waiting to retry. `--evidence-cache PATH` can hold the generated visual
review inputs on a separate volume. The campaign directory contains a hashed
reference to each cache receipt alongside the labels, attempt logs and videos.

`--transient-retries N` authorizes up to N additional attempts per stage for
temporary rate limits, connection failures and timeouts. Set the exponential
backoff range with `--retry-initial-seconds` and `--retry-max-seconds`. Each
retry preserves the failed runner record and its usage. An account or runner
startup failure holds new work and records the reason.

Keep the fixed inputs and output directory on retry. The same command with
`--retry-reason "reason"` creates another attempt for a failed stage and recovers
validated earlier reviews using their saved prompt hash and evidence receipt.
When a retry changes code or execution settings, `plan-revisions/` records
the reason and the revised plan against the initial plan hash. The final
manifest appears when every requested clip has passed review. Inspect
`report.json` for failures and consumption by attempt.
Review the pilot videos and measurements with the parent before expanding the run.

## Publish a stopped campaign

`finalize` takes a stopped, incomplete campaign and the same source and Web dataset.
It requires the parent stop record and launch receipt, a quiescent campaign lock,
and the original plan over the pinned inventory. Only labels saved before the stop
can enter the partial dataset. The command verifies the image tree against each
saved evidence receipt and revalidates the independent reviews, any necessary
adjudication, and the label timeline.
It can reconstruct missing result receipts and render missing review videos from the
hashed visual inputs. Reviewers are never launched by this command.

```bash
.venv/bin/python -m src.tasks.event_vlm.web_events \
  --source-root "$source_root" --web-dataset "$web" \
  finalize --campaign outputs/event_vlm/web-campaign \
  --dataset data/event_vlm/web-campaign --pilot "$pilot"
```

The partial manifest records the stop time, target and confirmed counts, and each
excluded clip with its saved stages. Its dataset directory is published atomically and
repeated finalization checks the existing bytes. The report records coverage by split
and channel, class counts, pre-adjudication agreement, and attempt times and tokens.
For interrupted attempts without terminal usage it uses the last saved cumulative
count, when available. These totals are observed usage and billing is unavailable.
The optional pilot comparison measures reproducibility on shared clips. The pilot
remains a separate dataset.

Use `sft/train/manifest.json` for training and `sft/val/manifest.json` for validation
and configuration selection. `evaluation/test/manifest.json` and its labels are
reserved for evaluation. Paths in each split manifest are relative to that split
directory. The [Web source adapter](../README.md#vlm入力と教師) verifies the split
and uses the prepared presentation timestamps for candidates and windows. The
dataset card describes the coverage bias from processing order.

## Outputs

| File | Contents |
| --- | --- |
| `inventory.json` | All input clip IDs and YouTube/channel provenance, PTS-based durations, fps, dimensions, media format and splits |
| `plan.json` | Label and guide version, input/code/config hashes, clip selection and worker settings |
| `clips/<clip_id>/labels.json` | Adopted events, excluded contacts and inclusive unlabelable spans |
| `clips/<clip_id>/<stage>/state.json` | Latest stage state, runner usage and elapsed time, with backoff and attempt records kept beside it |
| `clips/<clip_id>/review.mp4` | Review video with timestamps, adopted and excluded contacts, and unlabelable spans |
| `report.json` | Worker wall time, attempts and reported tokens, pre-adjudication agreement and adjudicated class distribution |
| `manifest.json` | Versioned dataset manifest with output hashes, review and audit references and class-by-channel counts |

`web_event_labels.v1` carries the Meiji v2 report and contact fields with
`sport="tennis"`, original frame index, clip/source PTS and seconds. Web clips
have no v1 event ledger, so the source v1 hash, source event ID and old label
fields are null. `source_ball_annotation_sha256` binds the actual auxiliary
annotation. `cam0` identifies the single view. Consumers can join on `clip_id`
and read the zero-based `frame` and `clip_pts` using the clip `time_base`.
The validator checks the label file against those source fields.
As in the Meiji reader, near/far names a hitter on a shot. A worker's hint on a
non-shot is omitted from the derived label and listed with its frame in the
attempt's normalization receipt, which includes the raw response hash.

```bash
.venv/bin/python -m src.tasks.event_vlm.web_events \
  --source-root "$source_root" --web-dataset "$web" \
  validate --labels "$pilot/clips/$first_clip/labels.json"
```

Agreement aligns primary and audit events monotonically within 100 ms using
true PTS and preserves exact-frame differences. The disagreement denominator is
matched pairs plus primary-only and audit-only events. Exclusion and unlabelable
disagreements remain in the per-clip audit. These measurements compare two
workers and provide input for visual review.
