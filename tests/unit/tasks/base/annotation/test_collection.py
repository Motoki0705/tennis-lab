from __future__ import annotations

import math
from fractions import Fraction

import pytest

from src.tasks.base.annotation.collection.contracts import (
    HistoricalSource,
    SourceCandidate,
    TimeWindow,
)
from src.tasks.base.annotation.collection.ledger import CollectionLedger
from src.tasks.base.annotation.collection.preparation import window_ranges
from src.tasks.base.annotation.media import Timeline
from src.tasks.base.annotation.paths import AnnotationLayout
from tests.support.tasks.base.annotation.collection_fixtures import layout as layout
from tests.support.tasks.base.annotation.collection_fixtures import (
    plan_for,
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
