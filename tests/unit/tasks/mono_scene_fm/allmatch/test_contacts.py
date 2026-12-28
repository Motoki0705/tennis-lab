"""The contacts of the scored clips, from the three places that hold them."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.allmatch import contacts
from src.tasks.mono_scene_fm.allmatch.contacts import Contacts, build
from src.tasks.mono_scene_fm.evaluation.common import ball_groups
from src.tasks.mono_scene_fm.training.data import Example
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json


def row(clip: str, camera: str, match: str, split: str = "val") -> dict[str, Any]:
    return dict(
        clip=clip,
        camera=camera,
        file=f"{clip}-{camera}.npz",
        match=match,
        split=split,
        media_sha256=f"{clip}/{camera}",
        num_frames=60,
    )


@pytest.fixture
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    reviewed = tmp_path / "reviewed"
    reviewed.mkdir()
    records = []
    for camera in ("cam0", "cam1"):
        path = reviewed / f"clip_009-{camera}.npz"
        np.savez(
            path,
            event_frame=np.array([10, 30], np.int32),
            event_kind=np.array(["shot", "bounce"]),
        )
        records.append(
            dict(
                clip="clip_009",
                camera=camera,
                file=path.name,
                sha256=file_sha256(path),
            )
        )
    save_json(dict(examples=records), reviewed / "manifest.json")
    monkeypatch.setattr(contacts, "TEACHER", file_sha256(reviewed / "manifest.json"))

    events = tmp_path / "events"
    events.mkdir()
    # Another recording has contacts too. It trains and is not asked for.
    found = {
        "video_002/clip_003": [dict(frame=5, kind="net"), dict(frame=20, kind="shot")],
        "video_000/clip_003": [dict(frame=7, kind="shot")],
    }
    save_json(found, events / "events.json")
    save_json(
        dict(
            status="confirmed",
            time_base="cam0",
            files={"events.json": file_sha256(events / "events.json")},
        ),
        events / "manifest.json",
    )

    record = tmp_path / "record"
    record.mkdir()
    (record / "clip_024.json").write_text("{}")
    video = [dict(sha256=f"match_006-clip_024/cam{v}") for v in range(3)]
    save_json(
        dict(
            match="match_006",
            clips=[
                dict(
                    clip="clip_024",
                    frames=60,
                    videos=video,
                    ball="clip_024.json",
                    ball_sha256=file_sha256(record / "clip_024.json"),
                )
            ],
        ),
        record / "clips.json",
    )
    marks = [
        SimpleNamespace(frame=40, kind="bounce"),
        SimpleNamespace(frame=12, kind="shot"),
    ]
    read = SimpleNamespace(annotation=SimpleNamespace(events=marks))
    monkeypatch.setattr(contacts, "imported", lambda _: read)
    source = SimpleNamespace(
        manifest_sha="a" * 64,
        rows=[
            row("match_001-clip_000", "cam0", "match_001", "train"),
            row("match_001-clip_009", "cam0", "match_001"),
            row("match_001-clip_009", "cam1", "match_001"),
            row("video_002-clip_003", "cam1", "match_006"),
            row("match_006-clip_024", "cam2", "match_006"),
        ],
    )
    return dict(source=source, teacher=reviewed, events=events, record=record)


def test_every_scored_clip_gets_the_contacts_of_its_own_place(
    places: dict[str, Any], tmp_path: Path
) -> None:
    counted = build(**places, output=tmp_path / "contacts.json")
    assert counted == {
        "match_001": dict(shot=1, bounce=1, net=0),
        "first clips of match_006": dict(shot=1, bounce=0, net=1),
        "added clips of match_006": dict(shot=1, bounce=1, net=0),
    }
    found = Contacts(tmp_path / "contacts.json", places["source"])
    assert found.clips.keys() == {
        "match_001-clip_009",
        "video_002-clip_003",
        "match_006-clip_024",
    }
    arrays = found.arrays("match_006-clip_024")
    assert arrays["event_frame"].tolist() == [12, 40]
    # Times within 4 frames of cam0, as E033 counts them.
    e = Example(
        dict(clip="match_006-clip_024", camera="cam2"),
        dict(frame=np.arange(30)),
        dict(cam0_frame=np.arange(30) * 2 + 0.5, **arrays),
        (),
        ball_2d=torch.ones(30, 4),
    )
    groups = ball_groups(e)
    assert np.flatnonzero(groups["shot"]).tolist() == [4, 5, 6, 7]
    assert np.flatnonzero(groups["bounce"]).tolist() == [18, 19, 20, 21]
    with pytest.raises(FileExistsError):
        build(**places, output=tmp_path / "contacts.json")


def test_contacts_of_other_clips_or_videos_are_refused(
    places: dict[str, Any], tmp_path: Path
) -> None:
    path = tmp_path / "contacts.json"
    build(**places, output=path)
    more = SimpleNamespace(**vars(places["source"]))
    more.rows = [*more.rows, row("match_006-clip_025", "cam0", "match_006")]
    with pytest.raises(ValueError, match="contacts of the scored clips"):
        Contacts(path, more)
    places["source"].rows[-1]["media_sha256"] = "another film"
    with pytest.raises(ValueError, match="another video"):
        build(**places, output=tmp_path / "other.json")
    manifest = places["events"] / "manifest.json"
    manifest.write_text(manifest.read_text().replace("confirmed", "proposal"))
    with pytest.raises(ValueError, match="confirmed contacts"):
        build(**places, output=tmp_path / "other.json")


def test_the_cameras_of_a_clip_have_to_agree(
    places: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = places["teacher"] / "clip_009-cam1.npz"
    np.savez(path, event_frame=np.array([11]), event_kind=np.array(["shot"]))
    manifest = places["teacher"] / "manifest.json"
    doc = json.loads(manifest.read_text())
    doc["examples"][1]["sha256"] = file_sha256(path)
    manifest.write_text(json.dumps(doc))
    monkeypatch.setattr(contacts, "TEACHER", file_sha256(manifest))
    with pytest.raises(ValueError, match="other contacts in cam1"):
        build(**places, output=tmp_path / "contacts.json")
