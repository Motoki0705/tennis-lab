"""Project the pinned A1 registry into the sample picker's catalog."""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from pathlib import Path
from typing import Any, TypedDict

from src.tasks.event_vlm.schema import Source
from src.tasks.event_vlm.sft.chat import Example

from ..registry import Registry
from ..ui_plugins.comparison import EVALUATION, OPTIONS
from .samples import A1_DATASET

_TEMPLATE = Path(__file__).with_name("sample_picker.html")


class PickerEvent(TypedDict):
    sample_id: str
    seconds: float
    source: Source
    label: dict[str, Any]


@dataclass(frozen=True)
class SamplePicker:
    registry: Registry
    data_root: Path

    @cached_property
    def page(self) -> str:
        dataset = self.registry.resolve_dataset(A1_DATASET)
        splits: dict[str, dict[str, dict[str, list[PickerEvent]]]] = {}
        for split in dataset.splits:
            sports: dict[str, dict[str, list[PickerEvent]]] = {}
            for sample in self.registry.list_samples(
                dataset.dataset_id, split, data_root=self.data_root
            ):
                row = sample.record
                if not isinstance(row, Example):
                    raise ValueError(f"Expected an A1 sample: {sample.sample_id}")
                clock = row.window.camera_views[0].source_clock
                ticks = clock.pts(row.candidate.original_frame) - clock.first_pts
                clips = sports.setdefault(row.sport, {})
                clips.setdefault(row.candidate.clip_id, []).append(
                    PickerEvent(
                        sample_id=sample.sample_id,
                        seconds=float(ticks * Fraction(*clock.time_base)),
                        source=row.candidate.source,
                        label=row.label.model_dump(mode="json"),
                    )
                )
            splits[split] = {
                sport: {
                    clip: sorted(
                        events, key=lambda event: (event["seconds"], event["sample_id"])
                    )
                    for clip, events in sorted(clips.items())
                }
                for sport, clips in sorted(sports.items())
            }

        data = json.dumps(
            {
                "dataset": dataset.dataset_id,
                "splits": splits,
                "conditions": {
                    label: [EVALUATION, *values]
                    for label, (_, values) in OPTIONS.items()
                },
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return _TEMPLATE.read_text("utf-8").replace(
            "<!-- catalog -->", data.replace("<", "\\u003c")
        )
