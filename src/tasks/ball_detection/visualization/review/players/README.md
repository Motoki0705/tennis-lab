# Player overlays

`PlayerCatalog` discovers `data_root/player_detection/poses-*/manifest.json`.
The UI uses the source name in `ball_dataset` to pair the selected Web, TrackNet
or Meiji images with the corresponding [pose publication](../../../../player_detection/annotation/pose/README.md).
A missing or corrupt publication is reported by the catalog. Refresh after changing
the publication.

`preview(identity, dataset, clip_id, start, count, mode)` takes the public
`BallDataset`. The reader verifies the pose publication, then checks the requested
clip by ID, media and shard SHA-256, geometry, time base, split and the full
frame/PTS, annotation and JPEG byte ranges. Other clips may be added or reordered.
The API checks file identities on cache hits.

`mode=reviewed` shows only adopted observations and their stored COCO-17 keypoints.
`mode=raw` shows observations with nonnegative detection rows. A `raw_kind` of
`boxes` returns `keypoints: null` and draws the recorded boxes and IDs. A value of
`keypoints` returns the original raw joints including their scores. The tracker and
the review both preserve missing frames.

Per source, at most two decoded clip arrays / 128 MiB are cached behind a lock.
Larger clips can be read but are not cached. Preview requests contain at most
64 frames. `frame_people` serializes observations and their trailing paths;
the display semantics are documented in the user guide below.

The service supplies status (`approved`, `needs_review`, `review_pending`, `pose_pending`,
`not_generated`, `skipped`, `failed`) independently of the chosen display mode.
Unavailable results have `available=false`; an observed-empty frame in an
available result has `available=true, people=[]`.

User operation is documented in the [Ball UI guide](../../README.md).
Tests: `tests/unit/tasks/ball_detection/visualization/review/players/`.
