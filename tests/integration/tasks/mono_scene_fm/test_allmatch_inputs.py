"""From the adopted tables to a finished part on a disk without renameat2."""

import errno
import json
from dataclasses import replace
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.allmatch import inputs
from src.tasks.mono_scene_fm.allmatch.inputs import AllMatchInputs, build, media
from src.tasks.mono_scene_fm.features import run, smoke
from src.tasks.mono_scene_fm.features.backbones import backbone
from src.tasks.mono_scene_fm.generate_dataset import dataset
from src.tasks.mono_scene_fm.generate_dataset.inputs import calibration, timetable
from src.tasks.mono_scene_fm.multiview import ball2d, people
from src.tasks.mono_scene_fm.multiview.people import allmatch_clips
from src.tasks.mono_scene_fm.multiview.rectify import level
from src.tasks.mono_scene_fm.redraw import film
from src.tasks.mono_scene_fm.redraw.flip import MirroredInputs
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.atomic_rename import AtomicPublicationUnavailableError
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

VIEWS = [
    ("match_001-clip_000", "train", 5),
    ("match_002-clip_000", "train", 3),
    ("match_002-clip_001", "train", 5),
    ("video_002-clip_000", "val_match", 3),
    ("match_008-clip_000", "practice", 3),
]


def recorded(path: Path, frames: int) -> None:
    path.parent.mkdir(parents=True)
    with av.open(str(path), "w") as writer:
        stream = writer.add_stream("libx264", rate=Fraction(60000, 1001))
        stream.width, stream.height, stream.pix_fmt = 1920, 1080, "yuv420p"
        stream.options = dict(crf="30", preset="ultrafast")
        for level_ in range(frames):
            picture: np.ndarray = np.full((1620, 1920), 40 * level_ + 16, np.uint8)
            picture[1080:] = 128
            writer.mux(
                stream.encode(av.VideoFrame.from_ndarray(picture, format="yuv420p"))
            )
        writer.mux(stream.encode())


@pytest.fixture
def adopted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.setattr(inputs, "ROLES", dict(train=3, val=0, val_match=1))
    directory, videos = tmp_path / "adopted", tmp_path / "videos"
    directory.mkdir()
    K = np.array([[1000.0, 0, 960], [0, 1000, 540], [0, 0, 1]])
    R = level(-31.5, 9)
    camera = calibration(PinholeCamera("cam0", K, R, -R @ np.array((8.7, -18.6, 2.8))))
    rows = []
    for clip, role, frames in VIEWS:
        path = videos / media(dict(clip=clip, camera="cam0"))
        recorded(path, frames)
        # The writer of the test stores 1/60000 s as the adopted videos do.
        table = {**timetable(np.arange(frames, dtype=np.int64) * 1001), **camera}
        file = directory / f"{clip}-cam0.npz"
        np.savez(file, **table)
        rows.append(
            dict(
                clip=clip,
                camera="cam0",
                role=role,
                file=file.name,
                frames=len(table["k"]),
                num_frames=frames,
                media=str(path),
                media_sha256=file_sha256(path),
                input=dict(path=f"inputs/{file.name}", sha256=file_sha256(file)),
                player_slots=[True, False, True, False],
                eval_ball=2,
            )
        )
    save_json(dict(schema_version=1, examples=rows), directory / "manifest.json")
    return directory, videos


def test_only_the_seven_matches_and_only_their_views(
    adopted: tuple[Path, Path], tmp_path: Path
) -> None:
    directory, videos = adopted
    digest = build(
        directory, tmp_path / "inputs", file_sha256(directory / "manifest.json")
    )
    source = AllMatchInputs(tmp_path / "inputs", videos, digest=digest)
    assert [(r["match"], r["split"]) for r in source.rows] == [
        ("match_001", "train"),
        ("match_002", "train"),
        ("match_002", "train"),
        ("match_006", "val"),
    ]
    assert "player_slots" not in (tmp_path / "inputs/manifest.json").read_text()
    part = AllMatchInputs(tmp_path / "inputs", videos, digest=digest, part="match_002")
    assert part.manifest_sha == source.manifest_sha == digest
    [first, second] = part.rows
    table = part.read(second)
    assert table["frame"].tolist() == [0, 2, 4]
    # The kept frames are 0, 2 and 4 of a film that gets brighter.
    shown = part.decode(second, table).mean((1, 2, 3))
    assert np.diff(shown) == pytest.approx([93, 93], abs=3)
    [_, clip] = allmatch_clips(part)
    [only] = allmatch_clips(part, "match_002-clip_001")
    assert only == clip and clip.clip_id == "match_002-clip_001"
    assert [(v.camera_id, v.num_frames) for v in clip.videos] == [("cam0", 5)]
    path = videos / first["media"]
    path.write_bytes((videos / second["media"]).read_bytes())
    with pytest.raises(ValueError, match="SHA-256"):
        part.decode(first, part.read(first))


@pytest.mark.parametrize("fault", ["another camera's facts", "another video"])
def test_a_table_that_is_not_of_this_view_is_refused(
    adopted: tuple[Path, Path], tmp_path: Path, fault: str
) -> None:
    directory, videos = adopted
    manifest = directory / "manifest.json"
    document = json.loads(manifest.read_bytes())
    row = document["examples"][1]
    if fault == "another video":
        row["media"] = str(
            videos / media(dict(clip="match_002-clip_001", camera="cam0"))
        )
    else:
        file = directory / row["file"]
        with np.load(file) as archive:
            np.savez(file, **archive, ball_3d=np.zeros((2, 3)))
        row["input"]["sha256"] = file_sha256(file)
    save_json(document, manifest)
    with pytest.raises(ValueError):
        build(directory, tmp_path / "inputs", file_sha256(manifest))
    assert not (tmp_path / "inputs").exists()


def test_a_part_is_finished_on_the_shared_disk_and_continues(
    adopted: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, videos = adopted
    digest = build(
        directory, tmp_path / "inputs", file_sha256(directory / "manifest.json")
    )
    source = AllMatchInputs(
        tmp_path / "inputs", videos, digest=digest, part="match_002"
    )

    def refuse(source: Path, destination: Path, *, flags: int) -> None:
        raise AtomicPublicationUnavailableError(errno.EINVAL, "no such rename")

    computed = []

    def generate(config: Any, model: Any, data: torch.Tensor, report: Any) -> Any:
        computed.append(report["input"]["clip"])
        if len(computed) == 2:
            raise RuntimeError("the job ends here")
        report["video_tokens"] = int(np.prod(report["shape"][:3]))
        return torch.zeros(report["shape"], dtype=torch.bfloat16)

    monkeypatch.setattr(dataset, "renameat2", refuse)
    monkeypatch.setenv("LSB_JOBID", "1")
    monkeypatch.setattr(run, "generate", generate)
    monkeypatch.setattr(
        smoke,
        "timed",
        lambda f: (f(), dict(seconds=1.0, peak_allocated=2, peak_reserved=3)),
    )
    config = backbone("vjepa")
    config = replace(
        config, spec=config.spec.model_copy(update=dict(dim=2, grid=(2, 2)))
    )
    identity = dict(**config.layout(), model_files_sha256="a" * 64)
    root = tmp_path / "share/part"

    def extract() -> Any:
        return run.extract(
            source, source.rows, root, config, identity, None, None, "all", shared=True
        )

    with pytest.raises(RuntimeError, match="ends here"):
        extract()
    assert not (root / "manifest.json").exists()
    result = extract()
    first, second = (r["clip"] for r in source.rows)
    assert computed == [first, second, second]
    assert result["manifest_sha256"] == file_sha256(root / "manifest.json")
    assert [r["clip"] for r in result["examples"]] == [first, second]


def test_the_stored_frames_are_those_of_the_videos(
    adopted: tuple[Path, Path], tmp_path: Path
) -> None:
    directory, videos = adopted
    digest = build(
        directory, tmp_path / "inputs", file_sha256(directory / "manifest.json")
    )
    source = AllMatchInputs(tmp_path / "inputs", videos, digest=digest)
    found = film.build(source, tmp_path / "frames", 2)
    assert found["views"] == len(source.rows) == 4
    frames = film.Frames(source, tmp_path / "frames")
    for row in source.rows:
        table = source.read(row)
        shown = source.decode(row, table)
        assert len(shown) == row["frames"] and shown.std() > 0
        np.testing.assert_array_equal(frames.decode(row, table), shown)
    mirrored = MirroredInputs(frames)
    assert [r["split"] for r in mirrored.rows] == ["train"] * 3
    row = mirrored.rows[2]
    shown = mirrored.decode(row, mirrored.read(row))
    np.testing.assert_array_equal(
        shown[:, :, ::-1], source.decode(row, source.read(row))
    )


def test_the_detectors_get_the_clips_of_the_part(
    adopted: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, videos = adopted
    root = tmp_path / "root"
    root.mkdir()
    videos.rename(root / "videos")
    document = json.loads((directory / "manifest.json").read_bytes())
    for row in document["examples"]:
        row["media"] = row["media"].replace(str(videos), str(root / "videos"))
    save_json(document, directory / "manifest.json")
    digest = build(directory, root / "inputs", file_sha256(directory / "manifest.json"))
    found: list[Any] = []
    pinned = partial(AllMatchInputs, digest=digest)
    for module in (ball2d, people):
        monkeypatch.setattr(module, "AllMatchInputs", pinned)
    monkeypatch.setattr(ball2d, "run", lambda source, rows, *rest: found.append(rows))
    monkeypatch.setattr(people, "configuration", lambda *settings: None)
    monkeypatch.setattr(people, "observe", lambda clips, *rest: found.append(clips))
    share = ["--part", "match_002", "--output", str(tmp_path / "out")]
    paths = ["--inputs", str(root / "inputs"), "--videos", str(root / "videos")]
    monkeypatch.setattr("sys.argv", ["ball2d", "detect", *paths, *share])
    ball2d.main()
    command = ["people", "observe", "--allmatch", str(root), *share]
    monkeypatch.setattr("sys.argv", [*command, "--clip", "match_002-clip_001"])
    people.main()
    rows, [clip] = found
    assert [r["clip"] for r in rows] == ["match_002-clip_000", "match_002-clip_001"]
    assert clip.clip_id == "match_002-clip_001"
    monkeypatch.setattr("sys.argv", ["people", "observe", "--allmatch", str(root)])
    with pytest.raises(SystemExit):
        people.main()
