"""Ordered, split-preserving selection of camera clips for both training entries."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
)

from src.tasks.ball_detection.data.datasets.contracts import (
    ClipMetadata,
    DatasetName,
    ExternalClip,
    MeijiClip,
    PositiveFloat,
    Split,
)
from src.tasks.ball_detection.data.datasets.reader import BallDataset, CameraClip
from src.tasks.ball_detection.data.teacher import Policy, PseudoLabels
from src.tasks.base.annotation.contracts import (
    Document,
    PositiveInt,
    content_digest,
    relative_path,
)


class DatasetSpec(Document):
    name: DatasetName
    root: str
    recording_kinds: list[Literal["3cam", "4cam"]] | None = None
    recording_ids: list[str] | None = None
    clip_ids: list[str] | None = None
    clip_limit: PositiveInt | None = None
    # Required for LATTE-MV, whose positions are pseudo labels; refused elsewhere.
    pseudo_labels: PseudoLabels | None = None

    @field_validator("pseudo_labels", mode="before")  # type: ignore[untyped-decorator]
    @classmethod
    def _only_positive(cls, value: object) -> object:
        if value is not None and value != "positive":
            raise ValueError(
                f"pseudo_labels must be 'positive', got {value!r}: LATTE-MV has no other "
                "supervision, so any other use leaves nothing to train or evaluate; "
                "leave latte_mv out of data.datasets to not use its pseudo labels"
            )
        return value

    @model_serializer(mode="wrap")  # type: ignore[untyped-decorator]
    def _identity(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # Recorded selections of the other datasets keep their identity without the key.
        data: dict[str, object] = handler(self)
        if self.pseudo_labels is None:
            data.pop("pseudo_labels", None)
        return data

    def model_post_init(self, __context: Any) -> None:
        relative_path(self.root)
        if (self.name == "latte_mv") != (self.pseudo_labels is not None):
            raise ValueError(
                "latte_mv needs pseudo_labels: positive; other datasets refuse it"
            )
        if self.recording_kinds is not None and self.name != "meiji":
            raise ValueError("Only Meiji has recording_kinds")
        for values in (self.recording_kinds, self.recording_ids, self.clip_ids):
            if values is not None and (not values or len(set(values)) != len(values)):
                raise ValueError("Selection lists must be nonempty and unique")
        if self.clip_ids is not None and self.clip_limit is not None:
            raise ValueError("Choose clip_ids or clip_limit")

    def select(self, dataset: BallDataset) -> list[ClipMetadata]:
        clips = [
            clip
            for clip in dataset.clips
            if (
                (
                    self.recording_kinds is None
                    or isinstance(clip, MeijiClip)
                    and clip.recording_kind in self.recording_kinds
                )
                and (
                    self.recording_ids is None
                    or clip.recording_id in self.recording_ids
                )
                and (self.clip_ids is None or clip.clip_id in self.clip_ids)
            )
        ]
        if not clips or (self.clip_limit is not None and self.clip_limit > len(clips)):
            raise ValueError(f"{self.name}: insufficient clips for selection")
        clips = clips[: self.clip_limit]
        for expected, found in (
            (self.clip_ids, {c.clip_id for c in clips}),
            (self.recording_ids, {c.recording_id for c in clips}),
            (
                self.recording_kinds,
                {c.recording_kind for c in clips if isinstance(c, MeijiClip)},
            ),
        ):
            if expected is not None and set(expected) != found:
                raise ValueError(
                    f"{self.name}: missing requested clips/recordings {set(expected) - found}"
                )
        return clips


class Selection(Document):
    datasets: list[DatasetSpec] = Field(min_length=1)
    teacher: Policy
    source_weights: dict[DatasetName, PositiveFloat] | None

    def model_post_init(self, __context: Any) -> None:
        names = {s.name for s in self.datasets}
        if len(names) != len(self.datasets):
            raise ValueError("Select each dataset once")
        if self.source_weights is not None and self.source_weights.keys() != names:
            raise ValueError("source_weights must name exactly the selected datasets")
        if self.source_weights is not None and not math.isfinite(sum(self.source_weights.values())):
            raise ValueError("Total source weight must be finite")

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> Selection:
        sampling = data["train_sampling"]
        selection: Selection = cls.model_validate(
            dict(
                datasets=data["datasets"],
                teacher=data["teacher"],
                source_weights=sampling["source_weights"]
                if sampling is not None
                else None,
            )
        )
        return selection


def source_name(dataset: DatasetName) -> str:
    # The reported source also fixes lexical quota tie-breaking and RNG order.
    return "chat_annotation" if dataset == "web" else dataset


@dataclass(frozen=True, slots=True)
class SelectedClip:
    metadata: ClipMetadata
    split: Split
    first_row: int
    pseudo_labels: PseudoLabels | None

    @property
    def endpoints(self) -> bool:
        """Stored coordinates map native endpoints to stored endpoints (Meiji 4cam and
        the external releases, ``datasets/external.py``)."""
        return isinstance(self.metadata, ExternalClip) or (
            isinstance(self.metadata, MeijiClip)
            and self.metadata.recording_kind == "4cam"
        )

    @property
    def source(self) -> str:
        return source_name(self.metadata.dataset)

    @property
    def scale(self) -> float:
        return float(self.metadata.image_size[0] / self.metadata.native_size[0])

    @property
    def xy_scale(self) -> tuple[float, float]:
        if not self.endpoints:
            return self.scale, self.scale
        w, h = self.metadata.image_size
        nw, nh = self.metadata.native_size
        return (w - 1) / (nw - 1), (h - 1) / (nh - 1)


class TrainingInputs:
    """Metadata and verified inventories. Decode annotations only for requested clips."""

    def __init__(
        self,
        selection: Selection,
        resolve: Callable[[str], Path],
        *,
        expected: Mapping[str, str] | None = None,
    ) -> None:
        self.selection = selection
        self.datasets: dict[DatasetName, BallDataset] = {}
        self.roots: dict[str, str] = {}
        self.clips: dict[str, SelectedClip] = {}
        first = 0
        for spec in selection.datasets:
            name = spec.name
            root = resolve(spec.root)
            dataset = BallDataset(
                root,
                name,
                expected_digest=None if expected is None else expected[name],
                clip_ids=spec.clip_ids,
            )
            self.datasets[name] = dataset
            self.roots[spec.root] = str(root)
            splits = dataset.splits.by_clip()
            for clip in spec.select(dataset):
                self.clips[clip.clip_id] = SelectedClip(
                    clip, splits[clip.clip_id], first, spec.pseudo_labels
                )
                first += clip.frame_count
        self.digests = {key: ds.digest for key, ds in self.datasets.items()}
        self.identity = dict(
            selection=selection.model_dump(mode="json"),
            digests=self.digests,
            clip_splits_sha256=content_digest(
                [(k, c.split) for k, c in self.clips.items()]
            ),
            clip_count=len(self.clips),
        )

    def snapshot(self) -> dict[str, Any]:
        return dict(**self.identity, roots=self.roots)

    @classmethod
    def reopen(cls, snapshot: dict[str, Any]) -> TrainingInputs:
        def resolve(relative: str) -> Path:
            path = Path(snapshot["roots"][relative])
            if not path.is_absolute():
                raise ValueError("Expected absolute dataset root")
            return path

        inputs = cls(
            Selection.model_validate(snapshot["selection"]),
            resolve,
            expected=snapshot["digests"],
        )
        if inputs.snapshot() != snapshot:
            raise ValueError("Dataset selection or clip/split identity changed")
        return inputs

    def read_clip(self, clip_id: str) -> CameraClip:
        return self.datasets[self.clips[clip_id].metadata.dataset].read_clip(clip_id)
