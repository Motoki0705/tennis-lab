import json

import pytest

from src.utils.checksum import dual_sha256
from tests.support.tennis_scene.evaluation.player_pose.temporal_detection_run_fixtures import (
    _pixels,
    _step,
)
from tests.support.tennis_scene.temporal_detection import _series
from tests.support.tennis_scene.temporal_detection import run as run


def test_sequential_condition_resets_and_round_trips_stride_two_rows(run, tmp_path):
    seen: dict[tuple[str, str], list[int]] = {}

    class DelayedDetector:
        lookahead_frames = 2
        pending: tuple[int, int] | None = None

        def reset(self, series):
            assert self.pending is None
            assert series not in seen
            self.seen = seen[series] = []

        def step(self, image, source_frame):
            assert image[0, 0, 0] == source_frame
            self.seen.append(source_frame)
            previous = self.pending
            self.pending = (source_frame, len(self.seen) - 1)
            if previous is None:
                return []
            frame, track_id = previous
            return [_step(run, frame, source_frame, track_id)]

        def flush(self):
            assert self.pending is not None
            frame, track_id = self.pending
            self.pending = None
            return [_step(run, frame, frame, track_id)]

    detector = DelayedDetector()
    grid = (0, 2, 3, 5)
    series = [_series(run, "004", camera, 6, grid) for camera in ("cam1", "cam2")]
    completed = [
        run.run_sequence.run_series(detector, item, 2, decode=_pixels)
        for item in series
    ]
    expected = {item.key(frame) for item in series for frame in grid}
    assert list(seen) == [
        run.sequence_contract.SeriesKey(item.clip_id, item.camera_id) for item in series
    ]
    assert list(seen.values()) == [list(grid), list(grid)]
    path = tmp_path / "archive"
    run.sequence_outputs.write_condition(
        path,
        completed,
        expected_frames=expected,
        model_id="fake",
        backend="pt16",
        settings={},
        provenance={},
    )
    archive = run.sequence_outputs.read_condition(path, expected_frames=expected)
    assert archive.receipt["input"]["nominal_stride"] == 2
    assert archive.receipt["input"]["nominal_input_fps"] == [60000, 2002]
    for item in series:
        observed = [archive.frames[item.key(frame)] for frame in grid]
        assert [step.last_consumed_frame for step in observed] == [2, 3, 5, 5]
        assert [step.tracks.track_ids.item() for step in observed] == list(range(4))
        assert all(step.raw.query_kind.tolist() == [0, 1] for step in observed)
        assert all(step.tracks.raw_index.tolist() == [1] for step in observed)

    full = _series(run, "004", "cam0", 6, grid)
    full_path = tmp_path / "full"
    run.sequence_outputs.write_condition(
        full_path,
        [run.run_sequence.run_series(DelayedDetector(), full, 1, decode=_pixels)],
        expected_frames={full.key(frame) for frame in grid},
        model_id="fake",
        backend="pt16",
        settings={},
        provenance={},
    )
    unscored = full.key(1)
    ((source_key, scoring, step),) = run.sequence_outputs.read_sidecar(
        full_path,
        run.sequence_outputs.read_receipt(full_path),
        selected={unscored},
    )
    assert (source_key, scoring, step.source_frame, step.last_consumed_frame) == (
        unscored,
        False,
        1,
        2,
    )

    # Detect a sidecar whose hash is correct but whose row numbers no longer
    # identify the same BBox and score as the canonical predictions.
    receipt_path, rows_path = path / "receipt.json", path / "sequence-rows.jsonl"
    rows = rows_path.read_text().splitlines()
    first = json.loads(rows[0])
    first["raw"]["scores"].reverse()
    rows[0] = json.dumps(first)
    rows_path.write_text("\n".join(rows) + "\n")
    archive.receipt["rows"]["sha256"] = dual_sha256(rows_path)
    receipt_path.write_text(json.dumps(archive.receipt))
    with pytest.raises(ValueError, match="row order"):
        run.sequence_outputs.read_condition(path, expected_frames=expected)
