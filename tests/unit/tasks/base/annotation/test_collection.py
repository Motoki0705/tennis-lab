from __future__ import annotations

import math
from collections.abc import Iterator
from fractions import Fraction

import av
import numpy as np
import pytest

from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
)
from src.tasks.base.annotation.collection.contracts import (
    AcquisitionReceipt,
    HistoricalSource,
    SourceCandidate,
    TimeWindow,
)
from src.tasks.base.annotation.collection.ledger import CollectionLedger
from src.tasks.base.annotation.collection.preparation import window_ranges
from src.tasks.base.annotation.collection.service import (
    Collection,
    SourceExcluded,
)
from src.tasks.base.annotation.contracts import (
    ArtifactRef,
)
from src.tasks.base.annotation.media import Timeline, encode_video
from src.tasks.base.annotation.paths import AnnotationLayout
from tests.support.tasks.base.annotation.collection_fixtures import (
    candidate,
    plan_for,
    select,
)
from tests.support.tasks.base.annotation.collection_fixtures import layout as layout


def test_historical_source_and_channel_cannot_be_collected_as_new(
    layout: AnnotationLayout,
) -> None:
    collection = Collection(layout, plan_for(layout, "old"))
    source = candidate(layout, collection.plan, "old-video")
    collection.register([source])
    receipt = read_document(
        layout, collection.acquire(source.source_id), AcquisitionReceipt
    )
    # Use a second isolated inventory while retaining the same pinned source files.
    history_layout = AnnotationLayout.testing(layout.repository / "history")
    old_media = receipt.source.media.model_copy(
        update={"role": "artifact", "path": "placeholder"}
    )
    # History may refer to existing data/checkpoint/artifact roots, not only new media.
    path = layout.repository / "data" / "historical.mp4"
    path.parent.mkdir()
    path.write_bytes(layout.artifact_path(receipt.source.media).read_bytes())
    old_media = old_media.model_copy(update={"role": "data", "path": "historical.mp4"})
    evidence = old_media
    ledger = CollectionLedger(history_layout)
    ledger.import_history(
        receipt.source.model_copy(update={"media": old_media}), evidence
    )
    new_plan = plan_for(history_layout, "new")
    ledger.register_campaign(new_plan)
    old_candidate = source.model_copy(
        update={"evidence": new_plan.selection, "local_media": old_media}
    )
    assert (
        ledger.register_source(new_plan, old_candidate).disposition
        == "duplicate_source"
    )
    assert (
        ledger.register_source(
            new_plan, old_candidate.model_copy(update={"video_id": "another"})
        ).disposition
        == "duplicate_channel"
    )


def test_incomplete_historical_download_still_reserves_source_and_channel(
    layout: AnnotationLayout,
) -> None:
    plan = plan_for(layout)
    ledger = CollectionLedger(layout)
    historical = HistoricalSource(
        provider="youtube",
        channel_id="old-channel",
        video_id="old-video",
        origin_url="https://www.youtube.com/watch?v=old-video",
    )
    ledger.import_history(historical, plan.selection)
    ledger.import_history(historical, plan.selection)
    ledger.register_campaign(plan)
    candidate = SourceCandidate(
        provider="youtube",
        channel_id="old-channel",
        video_id="old-video",
        title="fixture",
        origin_url=historical.origin_url,
        selection_reason="fixture",
        evidence=plan.selection,
    )
    assert ledger.register_source(plan, candidate).disposition == "duplicate_source"
    assert (
        ledger.register_source(
            plan, candidate.model_copy(update={"video_id": "different"})
        ).disposition
        == "duplicate_channel"
    )
    with ledger.registry.transaction() as db:
        assert db.execute("SELECT count(*) FROM source_content").fetchone()[0] == 0
    with pytest.raises(ValueError, match="historical source"):
        ledger.import_history(
            historical.model_copy(update={"channel_id": "changed"}), plan.selection
        )


@pytest.mark.parametrize("across_sources", [True, False])
def test_shared_clip_excludes_source_atomically_and_recovers_receipt(
    layout: AnnotationLayout,
    monkeypatch: pytest.MonkeyPatch,
    across_sources: bool,
) -> None:
    collection = Collection(layout, plan_for(layout, lead=1, videos_per_channel=1))
    sources = []
    for index in range(2 if across_sources else 1):
        path = layout.path("campaigns", "inputs", f"shared-{index}.mp4")

        # A shared second clip, or two identical clips within one selection.
        def frames(first_value: int) -> Iterator[tuple[av.VideoFrame, int, int]]:
            for frame_index in range(320):
                value = 100 if frame_index >= 160 or not across_sources else first_value
                frame = av.VideoFrame.from_ndarray(
                    np.full((32, 64, 3), value, np.uint8), format="rgb24"
                )
                # Match keyframe placement too, so both encoded clips are identical.
                frame.pict_type = av.video.frame.PictureType.I
                yield frame, frame_index * 100, 100

        encode_video(
            path,
            width=64,
            height=32,
            time_base=Fraction(1, 1000),
            rate=Fraction(10),
            frames=frames(20 + index * 40),
            crf=0,
            preset="ultrafast",
        )
        source = candidate(
            layout,
            collection.plan,
            f"source-{index}",
            f"channel-{index}",
            media=annotation_reference(layout, path),
        )
        collection.register([source])
        select(collection, source)
        sources.append(source)
        if index == 0 and across_sources:
            collection.prepare(source.source_id)
    first, duplicate = sources[0], sources[-1]
    if across_sources:
        assert first.local_media is not None and duplicate.local_media is not None
        assert first.local_media.digest != duplicate.local_media.digest
    with monkeypatch.context() as patch:
        patch.setattr(
            collection.ledger,
            "record_preparation",
            lambda *_: (_ for _ in ()).throw(RuntimeError("receipt gap")),
        )
        with pytest.raises(RuntimeError, match="receipt gap"):
            collection.prepare(duplicate.source_id)
    receipt_path = layout.path(
        "sources",
        duplicate.source_id,
        collection.plan.preparation.digest,
        "prepared.json",
    )
    published = annotation_reference(layout, receipt_path)
    monkeypatch.setattr(
        "src.tasks.base.annotation.collection.service.prepare_source",
        lambda *_: pytest.fail("must not regenerate published clips"),
    )
    for _ in range(2):
        with pytest.raises(SourceExcluded, match="duplicate clip content"):
            collection.prepare(duplicate.source_id)
    row = collection.ledger.source(collection.plan, duplicate.source_id)
    assert row["state"] == "excluded"
    assert ArtifactRef.model_validate_json(row["preparation"]) == published
    assert first.source_id in row["reason"]
    assert collection.ledger.record_preparation(collection.plan, published) is False
    assert collection.ledger.summary(collection.plan)["prepared_clips"] == (
        2 if across_sources else 0
    )
    assert collection.ledger.summary(collection.plan)["annotation_tasks"] == (
        4 if across_sources else 0
    )
    replacement = candidate(
        layout, collection.plan, "replacement", duplicate.channel_id
    )
    assert collection.register([replacement])[0].disposition == "registered"
    collection.acquire(replacement.source_id)
    expected_states = {"excluded": 1, "acquired": 1}
    if across_sources:
        expected_states["prepared"] = 1
    assert (
        collection.ledger.summary(collection.plan)["sources_by_state"]
        == expected_states
    )


def test_short_or_outside_windows_do_not_pad_or_publish(
    layout: AnnotationLayout,
) -> None:
    collection = Collection(layout, plan_for(layout))
    source = candidate(layout, collection.plan, "first")
    collection.register([source])
    select(
        collection,
        source,
        windows=(TimeWindow(start=0.0, stop=1.0, target_start=0.0, target_stop=1.0),),
    )
    with pytest.raises(ValueError, match="too few real frames"):
        collection.prepare(source.source_id)
    assert collection.ledger.summary(collection.plan)["prepared_clips"] == 0
    timeline = Timeline(64, 32, Fraction(1, 10), Fraction(10), (0, 1, 3), (1, 2, 2))
    with pytest.raises(ValueError, match="beyond"):
        window_ranges(
            timeline, TimeWindow(start=0.0, stop=1.0, target_start=0.0, target_stop=1.0)
        )
    with pytest.raises(ValueError, match="no complete"):
        window_ranges(
            timeline,
            TimeWindow(start=0.15, stop=0.25, target_start=0.15, target_stop=0.25),
        )


@pytest.mark.parametrize("frame_count", [10, 500], ids=["rounded-down", "rounded-up"])
def test_window_ranges_use_float_pts_boundaries(frame_count: int) -> None:
    timeline = Timeline(
        64,
        32,
        Fraction(1, 30),
        Fraction(30),
        tuple(range(frame_count)),
        (1,) * frame_count,
    )
    start = float(timeline.boundary(1))
    stop = float(timeline.boundary(frame_count))
    window = TimeWindow(start=start, stop=stop, target_start=start, target_stop=stop)
    media, target = window_ranges(timeline, window)
    assert (media.start, media.stop) == (1, frame_count)
    assert (target.start, target.stop) == (0, frame_count - 1)
    with pytest.raises(ValueError, match="beyond"):
        window_ranges(
            timeline, window.model_copy(update={"stop": math.nextafter(stop, math.inf)})
        )
