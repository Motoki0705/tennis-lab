"""Record delayed sequence outputs and project their scoring rows to the existing JSONL format."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol

import numpy as np
from media_plan import MediaSeries, media_plan
from numpy.typing import NDArray
from protocol import EVALUATION_ID, EVALUATION_SHA256, prediction_rows
from sequence_contract import RawRows, StepOutput, TrackRows, validate_step_output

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


@dataclass(frozen=True)
class ScoringArchive:
    receipt: dict[str, Any]
    frames: Mapping[FrameKey, StepOutput]


def _checked_path(destination: Path, name: str, pin: Mapping[str, Any]) -> Path:
    path = destination / name
    if pin["path"] != name or dual_sha256(path) != pin["sha256"]:
        raise ValueError(f"Sequence output SHA-256 or name mismatch: {path}")
    return path


def _boxes(rows: Mapping[str, Any]) -> NDArray[np.float32]:
    return (
        np.empty((0, 4), dtype=np.float32)
        if rows["boxes_xyxy"] == []
        else np.asarray(rows["boxes_xyxy"], dtype=np.float32)
    )


def _integers(values: list[int], dtype: type[np.uint8] | type[np.int64]) -> Any:
    limit = np.iinfo(dtype)
    if any(
        type(value) is not int or not limit.min <= value <= limit.max
        for value in values
    ):
        raise ValueError("Sequence row attributes must be in-range JSON integers")
    return np.asarray(values, dtype=dtype)


def _read_step(record: dict[str, Any], size_wh: Sequence[int]) -> StepOutput:
    raw, tracks = record["raw"], record["tracks"]
    if raw is None or tracks is None or record["unavailable_reason"] is not None:
        raise ValueError("The approved detectors require both streams at every input")
    result = StepOutput(
        record["source_frame"],
        record["last_consumed_frame"],
        RawRows(
            _boxes(raw),
            np.asarray(raw["scores"], dtype=np.float32),
            _integers(raw["query_kind"], np.uint8),
        ),
        TrackRows(
            _boxes(tracks),
            np.asarray(tracks["scores"], dtype=np.float32),
            _integers(tracks["track_ids"], np.int64),
            _integers(tracks["origin"], np.uint8),
            _integers(tracks["raw_index"], np.int64),
        ),
    )
    width, height = size_wh
    validate_step_output(result, (height, width))
    return result


def read_receipt(destination: Path) -> dict[str, Any]:
    receipt = json.loads((destination / "receipt.json").read_bytes())
    if receipt["schema"] != "meiji_temporal_detection_receipt_v1":
        raise ValueError(f"Unrecognized sequence receipt: {destination}")
    if receipt["input"]["evaluation"] != {
        "id": EVALUATION_ID,
        "manifest_sha256": EVALUATION_SHA256,
    }:
        raise ValueError("Sequence receipt uses a different evaluation manifest")
    return receipt


def read_sidecar(
    destination: Path,
    receipt: Mapping[str, Any],
    *,
    selected: set[FrameKey] | None = None,
) -> Iterator[tuple[FrameKey, bool, StepOutput]]:
    """Read native rows, including source frames outside the scoring grid."""
    path = _checked_path(destination, "sequence-rows.jsonl", receipt["rows"])
    planned = {
        (row["clip_id"], row["camera_id"]): row for row in receipt["input"]["series"]
    }
    boundaries = {(row["clip_id"], row["camera_id"]): row for row in receipt["series"]}
    if boundaries.keys() != planned.keys():
        raise ValueError("Sequence receipts and the input plan disagree on series")
    with path.open(encoding="utf-8") as handle:
        for series in sorted(planned):
            entry = planned[series]
            boundary = boundaries[series]
            input_frames = entry["requested_source_frames"]
            if (
                boundary["reset"] is not True
                or boundary["emitted_frames"] != len(input_frames)
                or boundary["unavailable_frames"]
            ):
                raise ValueError(f"Incomplete series receipt for {series}")
            consumed = set(input_frames)
            scoring = set(entry["scoring_source_frames"])
            for frame in input_frames:
                key = FrameKey(*series, frame)
                line = handle.readline()
                if not line:
                    raise ValueError(f"Missing sequence row at {key}")
                if selected is not None and key not in selected:
                    continue
                row = json.loads(line)
                if (
                    row["clip_id"],
                    row["camera_id"],
                    row["source_frame"],
                ) != key or row["scoring_frame"] is not (frame in scoring):
                    raise ValueError(
                        f"Sequence row differs from the fixed input at {key}"
                    )
                step = _read_step(row, entry["size_wh"])
                if (
                    step.last_consumed_frame not in consumed
                    or step.last_consumed_frame - frame
                    > boundary["lookahead_source_frames"]
                ):
                    raise ValueError(f"Sequence row violates its lookahead at {key}")
                yield key, frame in scoring, step
        if handle.readline():
            raise ValueError("Unexpected extra sequence sidecar rows")


def read_condition(
    destination: Path, *, expected_frames: set[FrameKey]
) -> ScoringArchive:
    """Verify both v1 projections and recover aligned raw and track scoring rows."""
    receipt = read_receipt(destination)
    canonical = {}
    for kind, suffix in (("raw", ""), ("tracks", "/native-track")):
        pin = receipt["outputs"][kind]
        header = prediction_rows.PredictionHeader(
            EVALUATION_ID,
            EVALUATION_SHA256,
            receipt["model_id"] + suffix,
            receipt["backend"],
            False,
        )
        if pin["header"] != header.as_json():
            raise ValueError(f"Sequence receipt header mismatch for {kind}")
        canonical[kind] = prediction_rows.read_predictions(
            _checked_path(destination, f"{kind}-predictions.jsonl", pin),
            header,
            expected_frames=expected_frames,
        )
    frames: dict[FrameKey, StepOutput] = {}
    for key, scoring, step in read_sidecar(destination, receipt):
        if not scoring:
            continue
        for kind in ("raw", "tracks"):
            expected = canonical[kind][key]
            saved = getattr(step, kind)
            if not (
                np.array_equal(expected.boxes_xyxy, saved.boxes_xyxy)
                and np.array_equal(expected.scores, saved.scores)
            ):
                raise ValueError(f"{kind} row order or values differ at {key}")
        frames[key] = step
    if frames.keys() != expected_frames:
        raise ValueError("Sequence sidecar differs from the scoring cohort")
    return ScoringArchive(receipt, frames)
