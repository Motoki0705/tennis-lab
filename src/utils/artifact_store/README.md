# Artifact stores

A store copies a local run tree to a second place. The caller names one store;
nothing falls back to another one.

| Class | Keeps | Use |
|---|---|---|
| `LocalArtifactStore` | no copy | output that stays on this machine |
| `GoogleDriveArtifactStore` | the current tree in one Drive folder | training and job records on Colab |
| `RcloneArtifactStore` | the current tree in one folder of an rclone remote | training on meiji-ia |
| `RcloneSnapshotStore` | immutable generations of the tree | a run whose earlier states must stay |

Do not use the rclone stores on Colab, which
[takes away a GPU on which rclone transfers](../../../.agents/skills/tennis-colab/references/runtime.md#rcloneを使わない理由).

## Google Drive

`GoogleDriveArtifactStore` works through the [Drive API client](../google_drive) and
needs only the standard library, because the Colab worker runs without the project's
environment.

- A save sends what differs in size or MD5. It never deletes: `remove_file` moves one
  file to the trash.
- A changed file keeps its Drive ID, and a file is visible only when it is complete.
- A file that changes while it is sent is tried three times. A file that disappears
  from the tree meanwhile is left out.
- The store waits up to 15 minutes for Drive to answer, then raises `ArtifactStoreError`.
- One store serves one thread at a time. Keep it between saves: it remembers the MD5 of
  files that have not changed.

## Verified snapshots

`RcloneSnapshotStore` publishes an immutable generation of a paused local run
directory. The caller owns the completion boundary and stops all writers while
`publish` runs. A training runner can call it synchronously after atomically
publishing a checkpoint and its latest pointer. Exceptions propagate to the
runner; there is no background retry or backend substitution.

```python
from pathlib import Path
from src.utils.artifact_store import RcloneSnapshotStore

store = RcloneSnapshotStore(
    Path("/absolute/run"), remote="gdrive",
    remote_root="tennis_lab/outputs/task/train/experiment/run-id",
    config_path=Path("/private/rclone.conf"),
)
receipt = store.publish("checkpoint-unique-generation")
```

Each generation contains the original relative files and `_SNAPSHOT.json`.
Publication checks the exact remote file set, sizes and MD5 values. The marker is
written last and checked again; its SHA-256 is returned only after verification.
Local SHA-256 uses the repository's independent-provider verifier. Missing hashes,
duplicate paths, changed local files or failed communication abort publication.
Reusing a complete or partial generation is rejected. Select a fresh generation
name after inspecting a failed attempt; no remote file is deleted or overwritten.

Save the receipt outside the published directory. To restore into a new, absent
local directory, construct a store for that directory and call:

```python
receipt = store.restore(
    "checkpoint-unique-generation", manifest_sha256="<saved-marker-sha256>",
)
```

Restore requires the pinned marker hash from the saved receipt, verifies its
schema and paths, checks remote content, downloads into a sibling temporary
directory, and verifies local SHA-256 before exposing the tree by rename. Existing
local trees are rejected. The snapshot API does not relocate paths inside files:
strict training resume must restore inputs and outputs at their original paths.

Use a single owner for a run's persistence. `publish(..., include=["relative/file", ...])`
can select an explicit file set. A checkpoint owner can include its latest
checkpoint/weights, both manifests, configuration and logs, while retaining older
checkpoints in their previous immutable generations. Omit `include` to publish
the entire tree. Selection never deletes prior generations or local files and
is recorded exactly in the marker. Publication and restoration receipts include
elapsed time; no retention policy is inferred.

## Single files through rclone

`RcloneArtifactStore.publish_file` uploads to a unique `.uploading-*` name, then
uses `moveto` to publish the final name. Only exit code 1 with the exact rclone
message `Source doesn't exist or is a directory and destination is a file`
(optionally preceded by a rclone timestamp) is retried, to allow a newly uploaded
source to become visible to Drive path lookup. There are at most 13 move attempts,
with 5 seconds between attempts (60 seconds of additional waiting in total,
excluding command execution). Each retry writes its number, delay and temporary
path to stderr. Exhaustion raises `ArtifactStoreError` with the attempt count and
last error; all other errors propagate immediately. Failed moves still trigger
best-effort deletion of the temporary file. Uploads and other store operations
are not retried by this policy.
