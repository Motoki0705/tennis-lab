import importlib
import json
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tasks.person_tracking.sequence import TrackEvidence
from src.tasks.person_tracking.strongsort_offline import ReconstructedTracks
from src.tennis_scene.evaluation.player_pose.scoring import FrameKey, ReferenceFrame
from src.tennis_scene.evaluation.player_pose.temporal_detection import (
    FrameContext,
    prepare_reference,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_tracking import (
    PersonTrackingOutput,
)
from src.utils import inference_benchmark as benchmark_harness
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark import (
    Backend,
    Batch,
    BenchmarkAdapter,
    BenchmarkCase,
)
from src.utils.video.types import FramePacket

RUN = (
    Path(__file__).resolve().parents[5]
    / "knowledge/runs/run-meiji-temporal-detr-detection"
)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.syspath_prepend(str(RUN))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    return SimpleNamespace(
        **{
            name: importlib.import_module(name)
            for name in (
                "media_plan",
                "protocol",
                "run_sequence",
                "sequence_contract",
                "sequence_outputs",
                "smoke_pt16",
                "speed",
                "temporal_conditions",
                "temporal_speed",
                "verify_temporal_onnx",
            )
        }
    )


def _series(run, clip, camera, frame_count, frames):
    return run.media_plan.MediaSeries(
        f"video_000/clip_{clip}",
        camera,
        Path(f"{camera}.mp4"),
        {"path": f"{camera}.mp4", "sha256": "b" * 64},
        frame_count,
        (4, 2),
        frames,
    )


@pytest.fixture
def standard_track_observations():
    near = [1, 2, 21, 52]
    far = [40, 8, 52, 32]
    moved = [43, 7, 55, 32]
    detections = PersonDetectionOutput(
        "cam3",
        np.array([0, 2, 4], dtype=np.int64),
        np.array([near, far, near, moved], dtype=np.float32),
        np.array([0.38, 0.85, 0.94, 0.63], dtype=np.float32),
        np.array([16, 20, 34, 57], dtype=np.int64),
    )
    observed = np.array([[True, False], [True, True]])
    boxes = np.array([[near, [0, 0, 0, 0]], [far, moved]], dtype=np.float32)
    tracks = PersonTrackingOutput(
        "cam3",
        np.array([11, 71], dtype=np.int64),
        boxes,
        observed,
        ((11,), (71,)),
        (),
        TrackEvidence(
            np.array([[16, -1], [20, 57]], dtype=np.int64),
            None,
            np.zeros((2, 2, 1), dtype=np.float32),
            np.zeros((2, 2), dtype=bool),
            "clipreid",
        ),
        ReconstructedTracks(
            np.array([[near, near], [far, moved]], dtype=np.float32),
            observed,
            np.array([[False, True], [False, False]]),
        ),
    )
    return detections, tracks


def test_standard_track_scores_use_observed_rows_only(run, standard_track_observations):
    score = importlib.import_module("score_standard_tracks")
    rows, ids = score.observed_predictions("clip", [0, 1], *standard_track_observations)
    first = FrameKey("clip", "cam3", 0)
    second = FrameKey("clip", "cam3", 1)
    assert ids[first].tolist() == [11, 71]
    assert rows[first].scores == pytest.approx([0.38, 0.85])
    assert ids[second].tolist() == [71]
    assert rows[second].scores == pytest.approx([0.63])
    assert rows[second].boxes_xyxy.tolist() == [[43, 7, 55, 32]]


def test_standard_track_rejects_same_box_from_wrong_frame(
    run, standard_track_observations
):
    score = importlib.import_module("score_standard_tracks")
    detections, tracks = standard_track_observations
    evidence = replace(
        tracks.evidence, detection_rows=np.array([[34, -1], [20, 57]], dtype=np.int64)
    )
    with pytest.raises(ValueError, match="exact detection in its source frame"):
        score.observed_predictions(
            "clip", [0, 1], detections, replace(tracks, evidence=evidence)
        )


def test_standard_track_pins_are_complete_and_reject_modified_ids(run, tmp_path):
    score = importlib.import_module("score_standard_tracks")
    path = RUN / "followup/standard-track-upstream.csv"
    pins = score.load_track_pins(path)
    assert set(pins) == {
        (f"video_000/clip_{clip}", f"{component}/{camera}")
        for clip in run.protocol.CLIP_FRAMES
        for component in score.COMPONENTS
        for camera in run.protocol.CAMERAS
    }
    changed = tmp_path / path.name
    changed.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="pin CSV differs"):
        score.load_track_pins(changed)


def test_scene_connection_keeps_source_rows_and_observed_native_features(run):
    connection = importlib.import_module("scene_connection")
    raw_type, track_type, step_type = (
        run.sequence_contract.RawRows,
        run.sequence_contract.TrackRows,
        run.sequence_contract.StepOutput,
    )
    video = connection.SourceVideo("cam3", Path("cam3.mp4"), "a" * 64, 3, 60.0, 40, 30)
    a, b, c = [[1, 2, 12, 22], [15, 4, 29, 22], [17, 4, 31, 22]]

    def raw(boxes, scores):
        return raw_type(
            np.asarray(boxes, np.float32).reshape(-1, 4),
            np.array(scores, np.float32),
            np.zeros(len(scores), np.uint8),
        )

    def tracks(boxes, scores, ids, origins, indexes):
        return track_type(
            raw(boxes, scores).boxes_xyxy,
            np.array(scores, np.float32),
            np.array(ids, np.int64),
            np.array(origins, np.uint8),
            np.array(indexes, np.int64),
        )

    steps = [
        step_type(
            0,
            0,
            raw([a, b], [0.8, 0.7]),
            tracks([b, a], [0.7, 0.8], [31, 5], [0, 1], [1, -1]),
        ),
        step_type(1, 1, raw([], []), tracks([b], [0.65], [31], [2], [-1])),
        step_type(
            2,
            2,
            raw([c, a], [0.66, 0.82]),
            tracks([a, c], [0.82, 0.66], [5, 31], [0, 0], [1, 0]),
        ),
    ]
    adapted = connection.adapt_sequence(video, steps, 0.8)
    decoder = adapted["decoder-retracked"]
    assert decoder.detections.frame_offsets.tolist() == [0, 1, 1, 2]
    assert decoder.detections.boxes_xyxy.tolist() == [a, a]
    native = adapted["native-ids"]
    assert native.detections.frame_offsets.tolist() == [0, 1, 1, 3]
    assert native.decoder_indices.tolist() == [1, 1, 0]
    det = native.detections
    features = dict(
        camera_id=video.camera_id,
        frame_offsets=det.frame_offsets,
        source_rows=det.source_rows,
        preprocessing_identity="b" * 64,
    )
    keypoints: NDArray[np.float32] = np.full((3, 17, 3), 1, np.float32)
    keypoints[:, 0, 0] = [8, 4, 19]
    pose = connection.PersonPoseFeaturesOutput(
        **features, keypoints=keypoints, model_identity="c" * 64
    )
    embeddings: NDArray[np.float32] = np.zeros((3, 1280), np.float32)
    embeddings[0, 11] = embeddings[2, 13] = 1.0
    appearance = connection.PersonAppearanceFeaturesOutput(
        **features,
        embeddings=embeddings,
        appearance_valid=np.array([True, False, True]),
        encoder="clipreid_vitb16_market1501",
        encoder_identity="d" * 64,
        frame_sha256=np.zeros((3, 32), np.uint8),
    )
    result = connection.native_tracks(video, det, native.native_ids, pose, appearance)
    assert result.track_ids.tolist() == [5, 31]
    assert result.observed.tolist() == [[False, False, True], [True, False, True]]
    assert result.boxes_xyxy[1, 2].tolist() == c
    assert result.evidence.detection_rows.tolist() == [[-1, -1, 1], [0, -1, 2]]
    assert result.evidence.poses[:, :, 0, 0].tolist() == [[0, 0, 4], [8, 0, 19]]
    assert result.evidence.appearance_valid.tolist() == [
        [False, False, False],
        [True, False, True],
    ]

    with pytest.raises(ValueError, match="Duplicate native ID"):
        connection.native_tracks(
            video, det, np.array([31, 31, 31], np.int64), pose, appearance
        )
    with pytest.raises(ValueError, match="source frames in display order"):
        connection.adapt_sequence(video, [steps[0], steps[2], steps[1]], 0.8)


def test_decoder_reads_display_order_and_nominal_stride_uses_published_grid(
    run, monkeypatch
):
    series = _series(run, "004", "cam1", 7, (0, 2, 3, 5, 6))
    counted = []

    def frames(path, *, max_frames):
        assert path == Path("cam1.mp4") and max_frames == 7
        for frame in range(7):
            counted.append(frame)
            yield FramePacket(frame, np.full((2, 4, 3), frame, dtype=np.uint8), (4, 2))

    monkeypatch.setattr(run.media_plan, "OpenCVVideoFrameReader", frames)
    assert list(series.inputs(1)) == list(range(7))
    assert list(series.inputs(2)) == [0, 2, 3, 5, 6]
    assert [
        (index, int(image[1, 3, 2]))
        for index, image in run.media_plan.decode_frames(series, series.inputs(2))
    ] == [(i, i) for i in (0, 2, 3, 5, 6)]
    assert counted == list(range(7))


def test_delayed_output_and_native_rows_keep_their_frame_and_reset_scope(run, tmp_path):
    ledgers = []
    resets = []
    for index, camera in enumerate(("cam1", "cam2")):
        series = _series(run, "004", camera, 3, (0, 2))
        ledger = run.sequence_outputs.SeriesLedger(
            series,
            1,
            lookahead_frames=1,
            reset=lambda camera_id=camera: resets.append(camera_id),
        )
        boxes = np.array(
            [[1, 0, 3, 2], [10 + index, 0, 20 + index, 2]], dtype=np.float32
        )
        raw = SimpleNamespace(
            boxes_xyxy=boxes,
            scores=np.array([0.5, 0.75]),
            query_kind=np.array([0, 1], dtype=np.uint8),
        )
        track = SimpleNamespace(
            boxes_xyxy=boxes[1:].copy(),
            scores=np.array([0.75]),
            track_ids=np.array([0], dtype=np.int64),
            origin=np.array([0], dtype=np.uint8),
            raw_index=np.array([1], dtype=np.int64),
        )
        ledger.consume(0)
        delayed = SimpleNamespace(
            source_frame=0, last_consumed_frame=1, raw=raw, tracks=track
        )
        with pytest.raises(ValueError, match="lookahead"):
            ledger.record(delayed)
        with pytest.raises(ValueError, match="fixed display order"):
            ledger.consume(2)
        ledger.consume(1)
        ledger.record(delayed)
        with pytest.raises(ValueError, match="duplication"):
            ledger.record(delayed)
        ledger.consume(2)
        ledger.record(
            SimpleNamespace(
                source_frame=1, last_consumed_frame=2, raw=raw, tracks=track
            )
        )
        boxes[1] = [90, 10, 95, 19]
        with pytest.raises(ValueError, match="explicit policy reason"):
            ledger.complete({})
        ledgers.append(ledger.complete({2: "official right boundary"}))

    expected = {item.series.key(frame) for item in ledgers for frame in (0, 2)}
    destination = tmp_path / "condition"
    run.sequence_outputs.write_condition(
        destination,
        ledgers,
        expected_frames=expected,
        model_id="model",
        backend="pt16",
        settings={"padding": "none"},
        provenance={"git_head": "f" * 40},
    )
    assert resets == ["cam1", "cam2"]
    receipt = json.loads((destination / "receipt.json").read_bytes())
    assert receipt["rows"]["sha256"] == dual_sha256(destination / "sequence-rows.jsonl")
    assert (
        len(receipt["series"]) == 2
        and receipt["series"][1]["observed_max_lookahead_source_frames"] == 1
    )
    events = [
        json.loads(line)
        for line in (destination / "sequence-rows.jsonl").read_text().splitlines()
    ]
    assert [
        (row["source_frame"], row["last_consumed_frame"], row["scoring_frame"])
        for row in events[:3]
    ] == [(0, 1, True), (1, 2, False), (2, None, True)]
    assert events[0]["raw"]["query_kind"] == [0, 1]
    assert events[0]["tracks"]["raw_index"] == [1]
    assert events[0]["tracks"]["origin"] == [0]
    assert events[0]["tracks"]["track_ids"] == events[3]["tracks"]["track_ids"] == [0]
    assert events[3]["raw"]["boxes_xyxy"][1] == [11, 0, 21, 2]
    for kind in ("raw", "tracks"):
        entry = receipt["outputs"][kind]
        path = destination / entry["path"]
        assert entry["sha256"] == dual_sha256(path)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert rows[0]["model_id"] == (
            "model" if kind == "raw" else "model/native-track"
        )
        assert [(row["camera_id"], row["source_frame"]) for row in rows[1:]] == [
            ("cam1", 0),
            ("cam1", 2),
            ("cam2", 0),
            ("cam2", 2),
        ]
        assert (
            rows[1]["boxes_xyxy"][-1]
            == events[0][kind]["boxes_xyxy"][-1]
            == [10, 0, 20, 2]
        )
        assert rows[2]["boxes_xyxy"] == []


def _step(run, frame, last, track_id, origin=0):
    contract = run.sequence_contract
    boxes = np.array([[2, 0, 4, 2], [0, 0, 2, 2]], dtype=np.float32)
    return contract.StepOutput(
        frame,
        last,
        contract.RawRows(
            boxes,
            np.array([0.875, 0.50], dtype=np.float32),
            np.array([0, 1], dtype=np.uint8),
        ),
        contract.TrackRows(
            boxes[1:],
            np.array([0.50], dtype=np.float32),
            np.array([track_id], dtype=np.int64),
            np.array([origin], dtype=np.uint8),
            np.array([1 if origin == 0 else -1], dtype=np.int64),
        ),
    )


def _pixels(series, indices):
    width, height = series.size_wh
    for index in indices:
        yield index, np.full((height, width, 3), index % 256, dtype=np.uint8)


def test_pt16_smoke_times_the_regular_stride_one_steps_through_sync(run):
    time = 0.0
    events = []

    def synchronize():
        nonlocal time
        events.append("sync")
        time += 0.125

    def reset(series):
        events.append(series)

    def step(image, frame):
        assert image[0, 0, 0] == frame
        events.append(frame)
        return [_step(run, frame, frame, track_id=48)]

    def flush():
        events.append("flush")
        return []

    detector = SimpleNamespace(
        model_id="test-model",
        backend="pt16",
        lookahead_frames=0,
        reset=reset,
        step=step,
        flush=flush,
    )
    timed = run.smoke_pt16.TimedDetector(detector, synchronize, clock=lambda: time)
    series = _series(run, "003", "cam0", 3, (0, 2))
    completed = run.run_sequence.run_series(timed, series, 1, decode=_pixels)
    assert timed.reset_ms == 125.0
    assert timed.step_ms == [125.0] * 3
    assert list(completed.emissions) == [0, 1, 2]
    key = run.sequence_contract.SeriesKey(series.clip_id, series.camera_id)
    assert events == [
        "sync",
        key,
        "sync",
        0,
        "sync",
        1,
        "sync",
        2,
        "sync",
        "flush",
        "sync",
    ]


@pytest.mark.parametrize(
    ("pair", "changed_id", "replay", "raises"),
    [
        (("pt32-cuda", "pt16"), 4, None, False),
        (("pt16", "trt16"), 4, True, True),
        (("pt16", "trt16"), 3, False, True),
        (("pt16", "trt16"), 3, True, False),
    ],
)
def test_gpu_precision_diagnostic_and_trt_gate_have_distinct_outcomes(
    run, tmp_path, pair, changed_id, replay, raises
):
    traces = []
    for backend, track_id in zip(pair, (3, changed_id), strict=True):
        path = tmp_path / f"{backend}.npz"
        output = _step(run, 0, 0, track_id)
        trace = {
            f"0/{role}/{field}": array
            for role, rows in (("raw", output.raw), ("track", output.tracks))
            for field, array in vars(rows).items()
        }
        np.savez(path, **trace)
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "model": "test-model",
                    "backend": backend,
                    "media_sha256": "a" * 64,
                    "clip": "video_000/clip_003",
                    "camera": "cam0",
                    "frames": [0],
                    "input_fps": 60,
                    "source_sha256": {"test": "b" * 64},
                    "trace_sha256": dual_sha256(path),
                    "reset_replay_exact": replay,
                    "engine_plan_sha256": {"frame": "c" * 64}
                    if backend == "trt16"
                    else None,
                }
            )
        )
        traces.append(path)
    receipt = tmp_path / "comparison.json"
    if raises:
        with pytest.raises(RuntimeError, match="Parity failed"):
            run.verify_temporal_onnx.compare(*traces, receipt)
    else:
        run.verify_temporal_onnx.compare(*traces, receipt)
    report = json.loads(receipt.read_text())
    assert report["native_track_id_rows_differ_at_frames"] == (
        [0] if changed_id != 3 else []
    )
    assert report["comparison_kind"] == (
        "gpu_precision_diagnostic" if pair[0] == "pt32-cuda" else "backend_parity"
    )
    assert report["passed"] == (changed_id == 3 and replay is True)
    assert all(
        metric["passed"] for metric in report["shared_detection_parity"].values()
    )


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


def test_current_origin_controls_observation_and_id_denominators(run):
    series = _series(run, "004", "cam1", 9, (0, 2, 4, 6, 8))
    frames = {
        series.key(frame): _step(run, frame, frame, track_id, origin)
        for frame, track_id, origin in (
            (0, 10, 0),
            (2, 11, 0),
            (4, 11, 1),
            (6, 99, 2),
            (8, 11, 0),
        )
    }
    reference = prepare_reference(
        {
            key: ReferenceFrame(
                np.array([10]),
                np.array([[0, 0, 2, 2]], dtype=float),
                np.zeros((1, 17, 2)),
                np.zeros((1, 17), dtype=bool),
            )
            for key in frames
        },
        {key: FrameContext(key.source_frame / 60, series.size_wh) for key in frames},
        run.protocol.TEMPORAL_POLICY,
    )
    archive = run.sequence_outputs.ScoringArchive(
        {
            "settings": {
                "condition": "fake",
                "detector": {"thresholds": {"birth": 0.80}},
            }
        },
        frames,
    )
    report = run.run_sequence.score_condition(archive, reference)
    assert report["native_track_rows_by_origin"] == {
        "current_decoder": 3,
        "held_or_predicted": 1,
        "unknown": 1,
    }
    metrics = report["diagnostics"]

    def recall(stream, mode):
        return metrics[stream][mode]["temporal"]["strata"]["overall"]["recall"]["0.50"]

    assert recall("raw", "official") == 0
    assert recall("raw", "score_ge_0_50") == 1
    assert recall("detection_queries", "score_ge_0_50") == 0
    for mode in ("official", "score_ge_0_50"):
        assert recall("observed_tracks", mode) == 3 / 5
        tracking = metrics["observed_tracks"][mode]["temporal"]["identity"]
        assert (
            tracking["switches"]
            == tracking["adjacent_matched_transitions_with_id"]
            == 1
        )
        assert tracking["fragmentations"] == 1
        assert tracking["recapture_id_changes"] == 0
        assert tracking["between_match_intervals_with_id"] == 2
        assert tracking["matched_observations_with_id"] == 3
        assert tracking["id_consistency"] == 2 / 3


def test_trt_condition_requires_parity_for_the_exact_plans(run, tmp_path):
    plan = {"frame": "1" * 64}
    pins = {"taq_motr.py": "2" * 64}
    graph = {"variant": "grid-fp16"}
    common = {"model": "taq-motr-mix", "source_sha256": pins, "frames": list(range(6))}
    evidence = {
        "passed": True,
        "errors": [],
        "reference": {**common, "backend": "pt16"},
        "candidate": {
            **common,
            "backend": "trt16",
            "reset_replay_exact": True,
            "export": graph,
            "engine_plan_sha256": plan,
        },
        "shared_detection_parity": {"raw": {"passed": True}, "track": {"passed": True}},
    }
    path = tmp_path / "parity.json"
    path.write_text(json.dumps(evidence))
    require = run.temporal_conditions.require_trt_parity
    assert require(path, "taq-motr-mix", graph, plan, pins) == dual_sha256(path)
    with pytest.raises(ValueError, match="does not certify"):
        require(path, "taq-motr-mix", graph, {"frame": "3" * 64}, pins)


class _Event:
    def __init__(self, timer):
        self.timer = timer
        self.position = 0

    def record(self):
        self.position = self.timer.gpu_ms

    def elapsed_time(self, end):
        return end.position - self.position


class _Clock:
    def __init__(self):
        self.ns = self.gpu_ms = self.pending = 0
        self.events = (_Event(self), _Event(self))

    def synchronize(self):
        self.ns += (1 + self.pending) * 1_000_000
        self.gpu_ms += self.pending
        self.pending = 0

    def forward(self):
        self.ns += 1_000_000
        self.gpu_ms += 1

    def memory_used_bytes(self):
        return 500

    def torch_peak_bytes(self):
        return (100, 200)


def test_stateful_speed_uses_each_reset_warmup_and_terminal_sync(run):
    clock = _Clock()
    timer = run.temporal_speed.FrameTiming(clock, Backend.PT16)
    calls = []

    class TimedDetector:
        lookahead_frames = 0

        def reset(self, series):
            assert clock.pending == 0
            self.count = 0
            calls.append(series)
            clock.pending = 3

        def step(self, image, source_frame):
            assert clock.pending == 0
            self.count += 1
            timer.preprocess(lambda: None)
            timer.forward("frame", clock.forward)
            clock.pending = 7 if self.count <= 30 else 2
            return [_step(run, source_frame, source_frame, self.count)]

        def flush(self):
            clock.pending = 4
            return []

    detector = TimedDetector()
    series = [
        _series(run, clip, camera, n, ())
        for clip, camera, n in (
            ("003", "cam0", 369),
            ("004", "cam3", 586),
            ("028", "cam1", 1288),
            ("028", "cam3", 1288),
        )
    ]
    manifest = run.speed.speed_manifest(series)
    samples = []
    for index, (item, window) in enumerate(
        zip(series[:3], manifest["blocks"], strict=True), 1
    ):
        timed, report = run.temporal_speed.measure_window(
            detector,
            window,
            _pixels(item, range(window["start"], window["stop_exclusive"])),
            lambda image, frame, include: timer.step(detector, image, frame, include),
            block=index,
            synchronize=clock.synchronize,
            clock=lambda: clock.ns,
            sample_memory=lambda: {"nvml_used_bytes": 500},
            collect_samples=True,
        )
        assert report["reset_ms"] == 4
        assert report["first_output_ms_from_first_step"] == 11
        assert report["whole_window_ms"] == sum(row.wall_ms for row in timed) + 4 + 5
        assert clock.pending == 0
        samples.extend(timed)
    assert [(key.clip_id, key.camera_id) for key in calls] == [
        (item.clip_id, item.camera_id) for item in series[:3]
    ]
    steady = run.speed.summarize_steady(samples, manifest)["summary"]
    assert len(samples) == 390
    assert steady["stage_wall"].samples == 300
    assert steady["stage_wall"].p50_ms == steady["stage_wall"].p95_ms == 6
    assert steady["model_gpu"].p50_ms == 1
    long_window = manifest["long"]
    long_samples, long_report = run.temporal_speed.measure_window(
        detector,
        long_window,
        _pixels(series[-1], range(1288)),
        lambda image, frame, include: timer.step(detector, image, frame, include),
        block=1,
        synchronize=clock.synchronize,
        clock=lambda: clock.ns,
        sample_memory=lambda: {"nvml_used_bytes": 500 + detector.count},
        collect_samples=False,
    )
    snapshots = long_report["memory_by_source_position"]
    assert not long_samples and long_report["processed_frames"] == 1288
    assert [row["processed_frames"] for row in snapshots] == [
        1,
        30,
        130,
        330,
        640,
        1288,
    ]
    assert snapshots[-1]["nvml_used_bytes"] - snapshots[1]["nvml_used_bytes"] == 1258


def test_speed_keeps_300_ordered_steady_samples_and_includes_terminal_sync(
    run, monkeypatch
):
    series = [
        _series(run, clip, camera, n, ())
        for clip, camera, n in (
            ("003", "cam0", 369),
            ("004", "cam3", 586),
            ("028", "cam1", 1288),
            ("028", "cam3", 1288),
        )
    ]
    manifest = run.speed.speed_manifest(series)
    assert [row["start"] for row in manifest["blocks"]] == [0, 200, 550]
    assert [row["stop_exclusive"] for row in manifest["blocks"]] == [130, 330, 680]
    assert manifest["long"]["stop_exclusive"] == 1288
    clock = _Clock()

    @contextmanager
    def open_runtime(*args, **kwargs):
        yield clock

    def infer(tail, stages):
        assert clock.pending == 0
        stages.measure_forward(Backend.PT16, clock.forward)
        clock.pending = tail

    monkeypatch.setattr(benchmark_harness, "_cuda_measurements", open_runtime)
    monkeypatch.setattr(benchmark_harness, "perf_counter_ns", lambda: clock.ns)
    ids = run.speed.expected_ids(manifest["blocks"])
    batches = [Batch(key, 99 if i % 130 < 30 else 9) for i, key in enumerate(ids)]
    report = benchmark_harness.benchmark(
        BenchmarkCase("test", Backend.PT16, 1, "image", "c" * 64),
        batches,
        {Backend.PT16: BenchmarkAdapter(Backend.PT16, lambda: infer, {})},
        protocol=run.speed.SHORT_PROTOCOL,
        parity_not_evaluated_reason="fixture",
    )
    steady = run.speed.summarize_steady(report.samples, manifest)
    assert clock.pending == 0 and len(report.samples) == 390
    assert steady["summary"]["stage_wall"].samples == 300
    assert (
        steady["summary"]["stage_wall"].p50_ms
        == steady["summary"]["stage_wall"].p95_ms
        == 12
    )
    assert steady["summary"]["model_gpu"].p50_ms == 1
    assert all(block["first_output_wall_ms"] == 102 for block in steady["blocks"])
    with pytest.raises(ValueError, match="frame count, block or order"):
        run.speed.summarize_steady(
            [report.samples[1], report.samples[0], *report.samples[2:]], manifest
        )


def test_paired_control_and_temporal_share_the_exact_prefix_and_timed_input_count(
    run, monkeypatch
):
    series = [
        _series(run, clip, camera, n, ())
        for clip, camera, n in (
            ("003", "cam0", 369),
            ("004", "cam3", 586),
            ("028", "cam1", 1288),
            ("028", "cam3", 1288),
        )
    ]
    manifest = run.speed.speed_manifest(series)
    clock = _Clock()
    seen: list[int] = []
    measured = run.temporal_speed.measure_window

    @contextmanager
    def open_runtime(*args, **kwargs):
        yield clock

    def infer(images, stages):
        assert len(images) == 1 and clock.pending == 0
        value = images[0]
        seen.append(value)
        stages.measure_forward(Backend.PT16, clock.forward)
        clock.pending = 7 if value % 130 < 30 else 2

    monkeypatch.setattr(benchmark_harness, "perf_counter_ns", lambda: clock.ns)
    monkeypatch.setattr(run.temporal_speed, "_cuda_measurements", open_runtime)
    monkeypatch.setattr(
        run.temporal_speed,
        "measure_window",
        lambda *args, **kwargs: measured(*args, **kwargs, clock=lambda: clock.ns),
    )
    ids = run.speed.expected_ids(manifest["blocks"])
    monkeypatch.setattr(
        run.temporal_speed,
        "_short_batches",
        lambda *args: [Batch(key, (index,)) for index, key in enumerate(ids)],
    )
    result = run.temporal_speed.measure_control(
        BenchmarkAdapter(Backend.PT16, lambda: infer, {}),
        series,
        manifest,
        "a" * 64,
        "model/pt16",
        {},
    )
    assert seen == list(range(390))
    assert [
        row["first_output_ms_from_first_step"] for row in result["short"]["windows"]
    ] == [10] * 3
    steady = result["short"]["steady"]["summary"]["stage_wall"]
    assert steady.samples == 300 and steady.p50_ms == 5
    assert "long" not in result
