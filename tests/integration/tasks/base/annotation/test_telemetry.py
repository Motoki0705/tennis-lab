from __future__ import annotations

from pathlib import Path

from src.tasks.base.annotation.artifacts import (
    read_document,
    write_asset,
)
from src.tasks.base.annotation.telemetry.capture import (
    capture,
    iter_responses,
    presented_images,
    verify_report,
)
from src.tasks.base.annotation.telemetry.contracts import (
    RenderedImage,
)
from src.tasks.base.annotation.workers.contracts import (
    Launch,
)
from tests.support.tasks.base.annotation.telemetry_fixtures import (
    Fixture,
    event,
    picture,
    usage,
)
from tests.support.tasks.base.annotation.telemetry_fixtures import fixture as fixture


def test_archive_uses_logged_bytes_not_overwritten_work_image_and_has_no_reasoning_export(
    fixture: Fixture,
) -> None:
    launch = read_document(fixture.layout, fixture.launch, Launch)
    current = Path(launch.directory) / "work" / "mutable.png"
    current.parent.mkdir(parents=True)
    current.write_bytes(picture("blue"))
    # No catalog entry for this mutable path: the evidence still archives the old red bytes.
    fixture.catalog = ()
    tool = fixture.tool("view", images=(picture(),))
    ref = fixture.run(
        tool[0],
        event(
            "event_msg",
            type="item_completed",
            item={"type": "ImageView", "path": current.as_uri()},
        ),
        tool[1],
        event("response_item", type="reasoning", summary="PRIVATE REASONING FIXTURE"),
        usage("a"),
    )
    response = next(iter_responses(fixture.layout, ref))
    image = response.tool_outputs[0].images[0]
    assert fixture.layout.artifact_path(image.image).read_bytes() == picture()
    assert image.binding == "unbound" and image.source is None
    report_dir = fixture.layout.artifact_path(ref).parent
    assert all(
        "PRIVATE REASONING FIXTURE" not in path.read_text()
        for path in report_dir.iterdir()
        if path.is_file()
    )
    current.write_bytes(picture("green"))
    assert (
        capture(
            fixture.layout,
            fixture.launch,
            fixture.execution,
            (),
            rollout=fixture.rollout,
        )
        == ref
    )


def test_identical_images_do_not_use_batch_order_to_guess_metadata(
    fixture: Fixture,
) -> None:
    original = fixture.catalog[0]
    second = RenderedImage(
        image=write_asset(
            fixture.layout, fixture.layout.path("cache", "same.png"), picture()
        ),
        metadata=write_asset(
            fixture.layout, fixture.layout.path("cache", "other.json"), b'{"frame":11}'
        ),
    )
    fixture.catalog = (original, second)
    tool = fixture.tool("view", images=(picture(), picture()))
    ref = fixture.run(
        tool[0],
        event(
            "event_msg",
            type="item_completed",
            item={
                "type": "ImageView",
                "path": fixture.layout.artifact_path(original.image).as_uri(),
            },
        ),
        event(
            "event_msg",
            type="item_completed",
            item={
                "type": "ImageView",
                "path": fixture.layout.artifact_path(second.image).as_uri(),
            },
        ),
        tool[1],
        usage("a"),
    )
    assert not presented_images(fixture.layout, ref)
    assert verify_report(fixture.layout, ref).unbound_image_inputs == 2
    response = next(iter_responses(fixture.layout, ref))
    for image in response.tool_outputs[0].images:
        assert image.image not in (original.image, second.image)
        assert fixture.layout.artifact_path(image.image).read_bytes() == picture()


def test_compaction_does_not_claim_discarded_context_images_were_seen(
    fixture: Fixture,
) -> None:
    ref = fixture.run(
        *fixture.tool("view", images=(picture(),)),
        event("compacted", message="replacement"),
        usage("a"),
    )
    assert verify_report(fixture.layout, ref).compactions == 1
    assert not presented_images(fixture.layout, ref)
