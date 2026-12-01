"""Record delayed sequence outputs and project their scoring rows to the existing JSONL format."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol

import numpy as np
from media_plan import MediaSeries, media_plan
from numpy.typing import NDArray
from protocol import EVALUATION_ID, EVALUATION_SHA256, prediction_rows

from src.tennis_scene.evaluation.player_pose.scoring import FrameKey, Predictions
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic


class RawOutput(Protocol):
    @property
    def boxes_xyxy(self) -> NDArray[np.floating]: ...

    @property
    def scores(self) -> NDArray[np.floating]: ...

    @property
    def query_kind(self) -> NDArray[np.uint8]: ...


class TrackOutput(Protocol):
    @property
    def boxes_xyxy(self) -> NDArray[np.floating]: ...

    @property
    def scores(self) -> NDArray[np.floating]: ...

    @property
    def track_ids(self) -> NDArray[np.int64]: ...

    @property
    def origin(self) -> NDArray[np.uint8]: ...

    @property
    def raw_index(self) -> NDArray[np.int64]: ...


class ModelOutput(Protocol):
    @property
    def source_frame(self) -> int: ...

    @property
    def last_consumed_frame(self) -> int: ...

    @property
    def raw(self) -> RawOutput | None: ...

    @property
    def tracks(self) -> TrackOutput | None: ...


@dataclass(frozen=True)
class OutputRows:
    predictions: Predictions
    attributes: Mapping[str, NDArray[np.integer]]

    def as_json(self) -> dict[str, Any]:
        return {
            "boxes_xyxy": self.predictions.boxes_xyxy.tolist(),
            "scores": self.predictions.scores.tolist(),
            **{key: values.tolist() for key, values in self.attributes.items()},
        }


def _copy_rows(
    rows: RawOutput | TrackOutput,
    attributes: Mapping[str, NDArray[np.integer]],
) -> OutputRows:
    predictions = Predictions(rows.boxes_xyxy.copy(), rows.scores.copy())
    if any(value.shape != predictions.scores.shape for value in attributes.values()):
        raise ValueError("Sequence attributes must align by exact prediction row index")
    return OutputRows(
        predictions, {key: value.copy() for key, value in attributes.items()}
    )


def _raw_rows(raw: RawOutput | None) -> OutputRows | None:
    if raw is None:
        return None
    if raw.query_kind.dtype != np.uint8 or (raw.query_kind > 1).any():
        raise ValueError("Decoder query_kind must contain uint8 values 0 or 1")
    return _copy_rows(raw, {"query_kind": raw.query_kind})


def _track_rows(tracks: TrackOutput | None, raw_count: int) -> OutputRows | None:
    if tracks is None:
        return None
    if (
        tracks.track_ids.dtype != np.int64
        or (tracks.track_ids < 0).any()
        or len(np.unique(tracks.track_ids)) != len(tracks.track_ids)
        or tracks.origin.dtype != np.uint8
        or (tracks.origin > 2).any()
        or tracks.raw_index.dtype != np.int64
        or ((tracks.raw_index < -1) | (tracks.raw_index >= raw_count)).any()
    ):
        raise ValueError("Invalid native ID, origin, or same-frame decoder row index")
    return _copy_rows(
        tracks,
        {
            "track_ids": tracks.track_ids,
            "origin": tracks.origin,
            "raw_index": tracks.raw_index,
        },
    )


@dataclass(frozen=True)
class Emission:
    last_consumed_frame: int
    raw: OutputRows | None
    tracks: OutputRows | None


@dataclass(frozen=True)
class CompletedSeries:
    series: MediaSeries
    stride: int
    lookahead_frames: int
    emissions: Mapping[int, Emission]
    unavailable: Mapping[int, str]


class SeriesLedger:
    """Validate the per-reset input and output boundary independently of the detector implementation."""

    def __init__(
        self,
        series: MediaSeries,
        stride: int,
        *,
        lookahead_frames: int,
        reset: Callable[[], None],
    ) -> None:
        if type(lookahead_frames) is not int or lookahead_frames < 0:
            raise ValueError("Lookahead must be a nonnegative count of source frames")
        self.series = series
        self.stride = stride
        self.lookahead_frames = lookahead_frames
        self._inputs = series.inputs(stride)
        self._consumed: set[int] = set()
        self._last_consumed = -1
        self._emissions: dict[int, Emission] = {}
        self._finished = False
        reset()

    def consume(self, frame: int) -> None:
        index = len(self._consumed)
        if self._finished or index >= len(self._inputs) or frame != self._inputs[index]:
            raise ValueError(
                f"Input is outside the fixed display order at {self.series.key(frame)}"
            )
        self._consumed.add(frame)
        self._last_consumed = frame

    def record(self, output: ModelOutput) -> None:
        frame = output.source_frame
        if (
            self._finished
            or frame not in self._consumed
            or frame in self._emissions
            or output.last_consumed_frame != self._last_consumed
            or not 0 <= output.last_consumed_frame - frame <= self.lookahead_frames
        ):
            raise ValueError(
                f"Invalid target frame, duplication, or lookahead at {self.series.key(frame)}"
            )
        raw = _raw_rows(output.raw)
        tracks = _track_rows(
            output.tracks, 0 if raw is None else len(raw.predictions.scores)
        )
        if raw is None and tracks is None:
            raise ValueError("An emitted frame must have at least one output kind")
        self._emissions[frame] = Emission(output.last_consumed_frame, raw, tracks)

    def complete(self, unavailable: Mapping[int, str]) -> CompletedSeries:
        if self._finished or len(self._consumed) != len(self._inputs):
            raise ValueError("Complete the planned series before publishing outputs")
        if unavailable.keys() != self._consumed - self._emissions.keys() or any(
            not reason.strip() for reason in unavailable.values()
        ):
            raise ValueError(
                "Every un-emitted source frame needs an explicit policy reason"
            )
        self._finished = True
        return CompletedSeries(
            self.series,
            self.stride,
            self.lookahead_frames,
            dict(self._emissions),
            dict(unavailable),
        )


def write_condition(
    destination: Path,
    series: Sequence[CompletedSeries],
    *,
    expected_frames: set[FrameKey],
    model_id: str,
    backend: str,
    settings: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> None:
    """Publish an atomic condition directory with raw, track and per-frame evidence."""
    if destination.exists():
        raise FileExistsError(destination)
    if not series:
        raise ValueError("Require at least one complete series")
    stride = series[0].stride
    if stride == 2 and backend != "pt16":
        raise ValueError("The scoring-grid sensitivity condition uses PT16")
    identity = {(item.series.clip_id, item.series.camera_id) for item in series}
    if len(identity) != len(series) or any(item.stride != stride for item in series):
        raise ValueError("Require unique series with one input stride per condition")

    outputs: dict[str, dict[FrameKey, Predictions]] = {"raw": {}, "tracks": {}}
    empty = Predictions(
        np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32)
    )
    seen: set[FrameKey] = set()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sequence-", dir=destination.parent) as scratch:
        staging = Path(scratch) / "condition"
        staging.mkdir()
        sidecar = staging / "sequence-rows.jsonl"
        with sidecar.open("w", encoding="utf-8") as handle:
            for item in sorted(
                series, key=lambda row: (row.series.clip_id, row.series.camera_id)
            ):
                scoring = set(item.series.score_frames)
                for frame in item.series.inputs(stride):
                    key = item.series.key(frame)
                    emission = item.emissions.get(frame)
                    raw = None if emission is None else emission.raw
                    tracks = None if emission is None else emission.tracks
                    if frame in scoring:
                        seen.add(key)
                        if raw is not None:
                            outputs["raw"][key] = raw.predictions
                        if tracks is not None:
                            outputs["tracks"][key] = tracks.predictions
                    record = {
                        **key._asdict(),
                        "scoring_frame": frame in scoring,
                        "last_consumed_frame": None
                        if emission is None
                        else emission.last_consumed_frame,
                        "unavailable_reason": item.unavailable.get(frame),
                        "raw": None if raw is None else raw.as_json(),
                        "tracks": None if tracks is None else tracks.as_json(),
                    }
                    handle.write(
                        json.dumps(record, allow_nan=False, separators=(",", ":"))
                        + "\n"
                    )
        if seen != expected_frames:
            raise ValueError("Series outputs differ from the pinned scoring cohort")
        unavailable_keys = {
            item.series.key(frame) for item in series for frame in item.unavailable
        }
        artifacts = {}
        for kind, predictions in outputs.items():
            if not predictions:
                continue
            missing = expected_frames - predictions.keys()
            if missing - unavailable_keys:
                raise ValueError(
                    f"The {kind} output is missing from some emitted scoring frames"
                )
            predictions.update(dict.fromkeys(missing, empty))
            condition = model_id if kind == "raw" else f"{model_id}/native-track"
            header = prediction_rows.PredictionHeader(
                EVALUATION_ID, EVALUATION_SHA256, condition, backend, False
            )
            path = staging / f"{kind}-predictions.jsonl"
            prediction_rows.write_predictions(
                path, header, predictions, expected_frames=expected_frames
            )
            artifacts[kind] = {
                "path": path.name,
                "sha256": dual_sha256(path),
                "header": header.as_json(),
            }
        if not artifacts:
            raise ValueError("No scoring output kind was emitted")
        write_json_atomic(
            staging / "receipt.json",
            {
                "schema": "meiji_temporal_detection_receipt_v1",
                "model_id": model_id,
                "backend": backend,
                "input": media_plan([item.series for item in series], stride),
                "series": [
                    {
                        "clip_id": item.series.clip_id,
                        "camera_id": item.series.camera_id,
                        "reset": True,
                        "lookahead_source_frames": item.lookahead_frames,
                        "observed_max_lookahead_source_frames": max(
                            (
                                row.last_consumed_frame - frame
                                for frame, row in item.emissions.items()
                            ),
                            default=None,
                        ),
                        "emitted_frames": len(item.emissions),
                        "unavailable_frames": dict(item.unavailable),
                    }
                    for item in series
                ],
                "outputs": artifacts,
                "rows": {"path": sidecar.name, "sha256": dual_sha256(sidecar)},
                "settings": dict(settings),
                "provenance": dict(provenance),
            },
        )
        staging.rename(destination)
