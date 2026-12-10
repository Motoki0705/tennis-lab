"""The picker is a projection of pinned registry rows with clip-relative time."""

import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    FrameClock,
    GroundTruth,
    PresentationClock,
    Source,
    Split,
    TargetView,
    Window,
    WindowView,
)
from src.tasks.event_vlm.serving.gateway.app import LiveModel, create_app
from src.tasks.event_vlm.serving.gateway.picker import SamplePicker
from src.tasks.event_vlm.serving.gateway.samples import A1_DATASET, Samples
from src.tasks.event_vlm.serving.registry import Registry
from src.tasks.event_vlm.sft.chat import Example, make_example
from src.tasks.event_vlm.sft.release import SCHEMA
from src.tasks.event_vlm.web_events import SPLIT_USES


def _example(clip: str, split: Split, source: Source, frame: int) -> Example:
    source_clock = (
        PresentationClock(
            time_base=(1, 100), frame_pts=(70, 75, 91, 100), last_duration=6
        )
        if source == "web_annotation"
        else FrameClock(time_base=(1, 20), first_pts=300, pts_step=1)
    )
    window_clock = (
        source_clock.window(0, 4)
        if isinstance(source_clock, PresentationClock)
        else FrameClock(time_base=(1, 20), first_pts=0, pts_step=1)
    )
    candidate = Candidate(
        clip_id=clip,
        candidate_id=f"{clip}/{source}/e{frame}",
        split=split,
        source=source,
        original_frame=frame,
        original_fps=(20, 1),
        camera_views=(
            TargetView(
                camera_id="cam0",
                pts=source_clock.pts(frame),
                time_base=source_clock.time_base,
            ),
        ),
        ground_truth=GroundTruth(
            event_id=f"e{frame}",
            original_frame=frame,
            kind="bounce",
            subtype="bounce",
            annotation_status="certain",
        ),
    )
    window = Window(
        candidate_id=candidate.candidate_id,
        clip_id=clip,
        split=split,
        original_fps=(20, 1),
        clip_frames=4,
        source_start=0,
        source_stop=4,
        target_frame=frame,
        camera_views=(
            WindowView(
                camera_id="cam0",
                size=(120, 80),
                source=Asset(path="source.mp4", sha256="a" * 64),
                video=Asset(path="window.mp4", sha256="b" * 64),
                source_clock=source_clock,
                window_clock=window_clock,
            ),
        ),
    )
    return make_example(candidate, window)


def test_registered_picker_serves_sorted_split_catalog_without_an_engine(
    tmp_path: Path,
) -> None:
    web = "web/</script>"
    partitions = {}
    for split, examples in (
        ("train", [_example("train-only", "train", "oracle_gt", 1)]),
        (
            "val",
            [
                _example(web, "val", "web_annotation", 2),
                _example("match", "val", "oracle_gt", 1),
                _example(web, "val", "web_annotation", 1),
            ],
        ),
        ("test", [_example("excluded", "test", "oracle_gt", 1)]),
    ):
        path = tmp_path / split / "examples.jsonl"
        path.parent.mkdir()
        content = "".join(row.model_dump_json() + "\n" for row in examples).encode()
        path.write_bytes(content)
        partitions[split] = {
            "use": SPLIT_USES[split],
            "examples": {
                "path": f"{split}/examples.jsonl",
                "sha256": hashlib.sha256(content).hexdigest(),
            },
        }
    manifest = json.dumps(
        {"schema_version": SCHEMA, "version": A1_DATASET, "partitions": partitions}
    ).encode()
    (tmp_path / "manifest.json").write_bytes(manifest)
    registry = Registry.model_validate_json(
        json.dumps(
            {
                "schema_version": 1,
                "models": [],
                "datasets": [
                    {
                        "dataset_id": A1_DATASET,
                        "kind": "a1",
                        "version": A1_DATASET,
                        "manifest": {
                            "path": "manifest.json",
                            "sha256": hashlib.sha256(manifest).hexdigest(),
                        },
                        "splits": ["train", "val"],
                    }
                ],
            }
        )
    )
    url = "http://127.0.0.1:8000"
    client = TestClient(
        create_app(
            Samples({}),
            {"m2-base": LiveModel("fixture", {})},
            {},
            lease_path=tmp_path / "missing-lease.json",
            journal_path=tmp_path / "journal.jsonl",
            preview_root=tmp_path / "previews",
            url=url,
            picker=SamplePicker(registry, tmp_path),
        )
    )
    opening = client.post(
        "/v1/chat/completions",
        json={
            "model": "m2-base",
            "messages": [{"role": "user", "content": "/samples"}],
            "stream": True,
        },
    )
    assert opening.status_code == 200
    marker = json.loads(opening.text.splitlines()[0].removeprefix("data: "))
    assert marker["tennis_lab_picker"] == url + "/samples"
    assert not (tmp_path / "journal.jsonl").exists()

    page = client.get("/samples")
    assert page.status_code == 200 and page.headers["content-type"].startswith(
        "text/html"
    )
    data = page.text.split('id="catalog" type="application/json">', 1)[1].split(
        "</script>", 1
    )[0]
    catalog = json.loads(data)
    assert catalog["dataset"] == A1_DATASET
    assert set(catalog["splits"]) == {"train", "val"}
    train = catalog["splits"]["train"]
    assert set(train) == {"soft_tennis"} and set(train["soft_tennis"]) == {"train-only"}
    val = catalog["splits"]["val"]
    assert set(val["soft_tennis"]) == {"match"} and set(val["tennis"]) == {web}
    assert val["soft_tennis"]["match"][0]["seconds"] == 0.05
    assert val["tennis"][web] == [
        {
            "sample_id": f"{web}/web_annotation/e{frame}",
            "seconds": time,
            "source": "web_annotation",
            "label": {"status": "resolved", "kind": "bounce", "subtype": "bounce"},
        }
        for frame, time in ((1, 0.05), (2, 0.21))
    ]
