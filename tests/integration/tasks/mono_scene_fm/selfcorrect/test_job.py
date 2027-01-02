"""E035 from its versions to the scores, on small files and the CPU.

The versions, their readers, the check, the training and the evaluation are the real
ones. Only the server, the GPU, the encoder with its renderer and the body are replaced.
"""

import functools
import json
import math
import shutil
import sys
from contextlib import ExitStack
from itertools import islice
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from src.tasks.mono_scene_fm.allmatch import job as check
from src.tasks.mono_scene_fm.allmatch import placement
from src.tasks.mono_scene_fm.allmatch.inputs import AllMatchInputs
from src.tasks.mono_scene_fm.compression.restored import restored
from src.tasks.mono_scene_fm.evaluation.metrics import PRIMARY
from src.tasks.mono_scene_fm.evaluation.postprocess import load_prediction
from src.tasks.mono_scene_fm.events import compare
from src.tasks.mono_scene_fm.features.store import example_key
from src.tasks.mono_scene_fm.redraw import film
from src.tasks.mono_scene_fm.redraw.film import Film, Frames
from src.tasks.mono_scene_fm.redraw.flip import MirroredInputs
from src.tasks.mono_scene_fm.scripts import flow
from src.tasks.mono_scene_fm.selfcorrect import contacts as events
from src.tasks.mono_scene_fm.selfcorrect import data as versions
from src.tasks.mono_scene_fm.selfcorrect import (
    estimates,
    job,
    movies,
    packed,
    reading,
    scope,
    steps,
    supply,
    tables,
    visual,
)
from src.tasks.mono_scene_fm.selfcorrect.config import NAME, PATH
from src.tasks.mono_scene_fm.selfcorrect.data import Views, is_mirrored
from src.tasks.mono_scene_fm.selfcorrect.order import steps as steps_of
from src.tasks.mono_scene_fm.selfcorrect.run import Parts
from src.tasks.mono_scene_fm.selfcorrect.score import (
    GEOMETRY_ONLY,
    REGISTERED,
    Sampler,
)
from src.tasks.mono_scene_fm.selfcorrect.study import Study
from src.tasks.mono_scene_fm.selfcorrect.updater import Updater
from src.tasks.mono_scene_fm.training import ending, pinned, recovery, saving
from src.tasks.mono_scene_fm.training.runner import same_statistics
from src.tasks.mono_scene_fm.training.saving import LAST, RECOVERY
from src.tasks.mono_scene_fm.training.snapshot import BEHIND
from src.tasks.mono_scene_fm.waiting import real
from src.tasks.mono_scene_fm.waiting.simulate import fixed
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.artifact_store import LocalArtifactStore, RcloneArtifactStore
from src.utils.io import save_json
from tests.integration.tasks.mono_scene_fm import test_allmatch_training as small
from tests.integration.tasks.mono_scene_fm.test_allmatch_training import (
    in_this_process,
    world,
)
from tests.integration.tasks.mono_scene_fm.test_fm_lifecycle import mini_body
from tests.support.tasks.mono_scene_fm.rally import shot
from tests.support.tasks.mono_scene_fm.selfcorrect import CPU, Sticks, decided, tiny

__all__ = ["world"]  # the fixture
GENERATORS = "rng", "dropout_rng"
RUN, OTHER_RUN = "20261229T000000Z-00ab", "20261229T000001Z-00ab"
OTHER = Sampler(2, "none")
PLAIN, FLIPPED = "allmatch-vitb21-v1", "allmatch-vitb21-flip-v1"


def picture(row):
    """The frames of a view: one level of grey, brighter on the left."""
    level = sum(row["file"].encode()) % 100
    frame: np.ndarray = np.full((448, 768, 3), level, np.uint8)
    frame[:, :384] += 100
    return np.repeat(frame[None], row["frames"], 0)


class Encoder:
    """Grids that follow the frames and the scene, in place of the real drawing."""

    def __init__(self):
        rng = torch.Generator().manual_seed(1)
        self.pattern = torch.randn(2, 3, small.SPEC.dim, generator=rng)
        self.sides = []
        self.scenes = []

    def __call__(self, scene, camera, frames, slots):
        level = frames[::2].float().mean((1, 2, 3)) / 100 + scene.ball[::2].mean(-1)
        left, right = frames[0, 0, 0, 0], frames[0, 0, -1, 0]
        self.sides.append(bool(left > right))
        self.scenes.append(scene)
        return level[:, None, None, None] * self.pattern


class FramesOnly:
    """In place of the renderer alone: the frames as they are, and what it got."""

    def __init__(self):
        self.scenes = []

    def __call__(self, scene, camera, frames, slots):
        assert len(frames) == len(scene.ball) and scene.pelvis.shape[1] == sum(slots)
        assert camera.K.shape == camera.R.shape == (3, 3) and camera.t.shape == (3,)
        self.scenes.append(scene)
        return frames


class Extraction:
    """The encoder that made the stored grids: it knows them by the frames of a view."""

    def __init__(self, stored):
        self.scale = 1.0
        self.grids: dict[tuple[int, int, int], torch.Tensor] = {}
        for frames, grid in stored:
            key = self.key(frames)
            assert key not in self.grids
            self.grids[key] = grid

    @staticmethod
    def key(frames):
        return len(frames), int(frames[0, 0, 0, 0]), int(frames[0, 0, -1, 0])

    def __call__(self, frames):
        return (self.grids[self.key(frames)].float() * self.scale).bfloat16()


def config(condition=NAME, **changes):
    spec = small.SPEC.model_copy(update=dict(version=PLAIN))
    values = dict(
        features=spec,
        flipped=FLIPPED,
        layers=2,
        redraw_layers=(2,),
        updates=30,
        checkpoint_every=10,
        validate_every=10,
    )
    return tiny(condition, **(values | changes))


def write_events(path, source):
    """A shot and a bounce in every clip, and an estimated ball in every view. Returns the
    digest of the table."""
    clips: dict[str, Any] = {}
    for row in source.rows:
        last = 2.0 * row["frames"]
        clip = clips.setdefault(row["clip"], dict(views={}))
        clip |= dict(
            known={kind: [[0, last]] for kind in events.KINDS},
            events=[shot("a", 5.2), dict(id="b", kind="bounce", frame=last / 2 + 6)],
            flights=[[5.2, last / 2 + 6]],
            disorder=[dict(first=last / 4, last=last / 4 + 1, reason="kink")],
        )
        frames = source.read(row)["frame"].astype(float).tolist()
        clip["views"][row["camera"]] = dict(
            cam0_frame=frames, ball_estimated=[3 * len(frames) // 4]
        )
    doc = dict(version=events.VERSION, inputs_sha256=source.manifest_sha, clips=clips)
    save_json(doc, path)
    return file_sha256(path)


@pytest.fixture
def host(world, tmp_path, monkeypatch):
    """The server: its versions, a job record, and one process after the other."""
    patch, source, nfs = monkeypatch, world.source, world.root / "nfs"
    small.write_features(nfs / PLAIN, source, source.rows, source.manifest_sha)
    mirrored = MirroredInputs(source)
    small.write_features(
        nfs / FLIPPED, mirrored, mirrored.rows, source.manifest_sha, seed=10_000
    )
    patch.setattr(AllMatchInputs, "decode", lambda self, row, table: picture(row))
    film.bind_version(nfs / film.VERSION, film._identity(), source.manifest_sha)
    records = [film.store(source, nfs / film.VERSION, row) for row in source.rows]
    film.finish(
        nfs / film.VERSION,
        film._identity(),
        records,
        source.manifest_sha,
        len(records),
    )

    encoder, frames_only = Encoder(), FramesOnly()
    extraction = Extraction(
        (
            torch.from_numpy(picture(row)[:, :, ::side].copy()),
            load_file(nfs / version / example_key(row) / "features.safetensors")[
                "features"
            ],
        )
        for rows, version, side in (
            (source.rows, PLAIN, 1),
            (mirrored.rows, FLIPPED, -1),
        )
        for row in rows
    )

    def parts(identity, device, disk, visual=True):
        frames = Frames(source, nfs / film.VERSION)
        assert frames.identity() == identity["frames"]
        nothing = job.nothing_is_drawn
        return Parts(
            Sticks(),
            encoder if visual else nothing,
            lambda rows: Film(frames, rows, disk, device),
            extraction if visual else nothing,
        )

    settings = [config()]
    table = write_events(world.root / "v1/events.json", source)
    published = []

    def send(command, **_):
        published.append(command[-1].removeprefix(f"{small.REMOTE}/"))

    archives = []

    drive = tmp_path / "drive"
    fetched: list[str] = []

    class Drive(LocalArtifactStore):
        """Has the files of a run that has left the server."""

        def fetch_file(self, path):
            # The watch over the reads waits for as long as this may take.
            assert disks[-1].progress.quiet() < -3600
            fetched.append(path.name)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(drive / path.name, path)

    disks = []

    def watched_disk(*arguments):
        disks.append(small.SharedDisk(*arguments))
        return disks[-1]

    def to_drive(output):
        drive.mkdir()
        for file in (output / "checkpoint.json", *output.rglob("*.ckpt")):
            shutil.move(file, drive / file.name)

    asked = []

    def archive(directory, remote, kind=RcloneArtifactStore):
        asked.append(remote)
        if directory.name == "result-files":
            archives.append(kind)
            return LocalArtifactStore(directory)
        return Drive(directory)

    def room(patches):
        """Some grids stay on disk with these, beside eight buffers for them."""
        return pinned.private_bytes(1) + patches * small.PATCH + job.BESIDE_THE_GRIDS

    replaced: dict[Any, dict[str, Any]] = {
        versions: dict(shared_feature_directory=lambda v: nfs / v),
        job: dict(
            versions=lambda: world.root / "v1",
            open_parts=parts,
            frames_only=lambda _: frames_only,
            SharedDisk=watched_disk,
            spawn_and_join=in_this_process,
            commit=lambda: "abc",
            Body=Mock(load=lambda *_: (mini_body(tmp_path), "sha")),
            shared=lambda: tmp_path,
            PLANNED=room(80),
            job_memory=lambda: (room(80) + placement.HEADROOM, math.inf),
        ),
        small.allmatch: dict(AllMatchInputs=lambda _: source),
        # The plan is that of a job. The grids here are tiny, whatever else runs.
        pinned: dict(ram_available=lambda: pinned.JOB_BYTES),
        scope: dict(
            load=lambda path=PATH: (
                settings[0] if path == PATH else decided(config(path.stem), table)
            ),
            OTHERS=(OTHER,),
            SMOKE_RAM=room(70),
        ),
        scope.FewViews: dict(clips=8),
        reading: dict(ROUNDS=(("ahead", 1), ("one by one", 1))),
        check: dict(spawn_and_join=in_this_process, UPDATES=40),
        # Two passes over 8 views, as they are and mirrored, as in the real check.
        recovery: dict(UPDATES=32, SAVED=16, WARMUP=2),
        ending: dict(subprocess=SimpleNamespace(run=send, CalledProcessError=OSError)),
        flow: dict(gpu_device=lambda: CPU, store=archive),
        torch.cuda: dict(
            mem_get_info=lambda _: (6, 10), get_device_name=lambda _: "none"
        ),
    }
    for module, values in replaced.items():
        for name, value in values.items():
            patch.setattr(module, name, value)
    patch.setattr(job, "UPDATES", 40)
    if torch.cuda.is_available():
        torch.cuda.init()
    patch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(name="none")
    )
    for name, value in dict(
        LSB_JOBID="1",
        TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT="a/outputs/mono_scene_fm/b/c/d",
        TENNIS_MEIJI_IA_DRIVE_OUTPUTS=small.REMOTE,
    ).items():
        patch.setenv(name, value)

    def start(run, *arguments):
        """One job. Returns its output directory."""
        directory = tmp_path / "runs" / run
        directory.mkdir(parents=True)
        small.job_record(patch, directory)
        # The record is of an earlier day, and the job has just begun.
        patch.setattr(check, "job_end", lambda: check.time.time() + 48 * 3600)
        patch.setattr(job, "job_end", check.job_end)
        (directory / "result-files").mkdir()
        patch.setattr("sys.argv", ["job", *arguments])
        job.main()
        return directory / "result-files"

    return SimpleNamespace(
        start=start,
        settings=settings,
        encoder=encoder,
        frames_only=frames_only,
        extraction=extraction,
        world=world,
        published=published,
        archives=archives,
        to_drive=to_drive,
        fetched=fetched,
        asked=asked,
        runs=tmp_path / "runs",
        module=sys.modules[__name__],
        patch=patch,
    )


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def compared_checkpoints(report):
    """That all of them were tested, and held their own update. Returns the runs."""
    found = report["recovery"]["checkpoints"]
    assert [row["update"] for row in found] == [16] * 3
    for row in found:
        assert row["updates_before_the_write"] >= BEHIND and row["different"] == []
        # Some weights change only with a drawing. The random numbers are copies already.
        assert row["tensors"] / 2 < row["tensors_changed_by_them"] < row["tensors"]
        assert row["tensors"] < row["items"]
    return set(found[0]["runs"])


def test_the_run_is_checked_trained_and_scored(host, tmp_path):
    output = host.start(RUN, "train", NAME)
    report = read(output / check.REPORT)
    assert report["passed"] and not report["recovery"]["failed"]
    assert compared_checkpoints(report) == {NAME}
    assert not list((tmp_path / "runs" / RUN).glob("check-*"))
    # The shortest view and the one closest to 301 times, against their own versions.
    compared = [
        (r["name"], r["flipped"], r["version"]) for r in report["stored_features"]
    ]
    assert compared == [
        (f"match_002-clip_00{i}-cam0", flipped, version)
        for i in (5, 0)
        for flipped, version in ((False, PLAIN), (True, FLIPPED))
    ]
    assert all(r["same_bits"] for r in report["stored_features"])
    timing = report["timing"]
    tried = [r["name"] for r in timing["longest"]]
    # The longest doubles and singles, as it is and mirrored, and then again.
    pair = ["match_002-clip_000-cam0"] * 2 + ["video_000-clip_001-cam0"] * 2
    assert tried == 2 * pair
    rows, trained = (
        lines(output / name) for name in (check.ROWS, "logs/version_0/metrics.jsonl")
    )
    assert len(rows) == 38 and len(trained) == 30
    keys = "name", "flipped", "draws", "redrawn"
    assert [[r[k] for k in keys] for r in rows[8:]] == [
        [r[k] for k in keys] for r in trained
    ]
    assert timing["disk_bytes_per_update"] > 0
    assert timing["update_seconds"] == max(
        timing["update_seconds_by_work"], timing["update_seconds_by_reads"]
    )
    # The run is the same as one without any check before it.
    summary = read(output / "summary.json")
    drawing = sum(r["redrawn"] for r in trained)
    assert summary["result"]["updates_with_drawing"] == drawing > 0
    assert summary["dataset"]["features"].keys() == {PLAIN, FLIPPED}
    assert summary["placement"]["disk"]["buffers"] == 8

    # Both sides of the pictures arrived, the mirrored ones turned.
    assert set(host.encoder.sides) == {True, False}

    # The evaluation may be repaired after the training. The record names both commits.
    host.to_drive(output)
    host.patch.setattr(job, "commit", lambda: "def")
    scored = host.start(OTHER_RUN, "evaluate", NAME, RUN, "all")
    assert host.fetched == ["checkpoint.json", LAST.name]
    found = read(scored / "summary.json")
    assert (found["training_commit"], found["commit"]) == ("abc", "def")
    assert found["generation_weights"] == "ema 0.999"
    assert found["result"].keys() == {REGISTERED.name, OTHER.name}
    main = found["result"][REGISTERED.name]
    assert {k: v["views"] for k, v in main.items()} == {"match_001": 1, "match_006": 4}
    its = main["match_006"]["steps"]
    assert [s["step"] for s in its if s["redrawn"]] == [5, 9, 13]
    for part in main:
        # The estimate of the last step is the scene that is scored.
        for key in PRIMARY:
            assert main[part]["steps"][-1]["errors"][key] == pytest.approx(
                main[part]["errors"][key], rel=1e-4
            )
        views = read(scored / REGISTERED.name / part / "views.json")
        assert {v["calls"]["drawing"] for v in views} == {3}
        for view in views:
            name = f"{view['clip']}-{view['camera']}.npz"
            path = scored / REGISTERED.name / part / "predictions" / name
            assert len(load_prediction(path, view["frames"]).ball) == view["frames"]

    compare_without_drawings(host, tmp_path)
    tabulate(host, scored, tmp_path, main)


def convert(host, tmp_path):
    """The codes of all training views. Returns the report and the BF16 grids."""
    root, output, patch = tmp_path / "codes", tmp_path / "conversion", host.patch
    output.mkdir()
    patch.setattr(packed, "cache_directory", lambda scheme: root / scheme)
    patch.setattr(packed, "load", config)
    patch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(output))
    where = ["--allmatch", str(host.world.root / "v1"), "--workers", "2"]
    patch.setattr("sys.argv", ["packed", *where])
    packed.main()
    rows, _ = Views(host.world.root / "v1", host.world.source).training_rows()
    bf16, grids = {}, host.world.root / "nfs"
    for row in rows:
        version = FLIPPED if is_mirrored(row) else PLAIN
        path = grids / version / example_key(row) / "features.safetensors"
        bf16[example_key(row), is_mirrored(row)] = load_file(path)["features"]
    return read(output / "conversion.json"), bf16


def test_a_training_from_codes_and_its_scores(host, tmp_path, monkeypatch):
    """The codes are made from the versions, and every update gets what they give back."""
    made, bf16 = convert(host, tmp_path)
    assert made["files"] == made["written"]["files"] == len(bf16)
    seen = []
    real = supply.pinned_prefetch

    def watched(examples, *arguments):
        for found in real(examples, *arguments):
            sample, _, _, size, info = found
            grid = bf16[sample.name, is_mirrored(sample.row)]
            assert torch.equal(sample.features, restored("Q1", grid))
            assert size == grid.nbytes * 17 / 32 and "decode_seconds" in info
            seen.append("disk_bytes" in info)
            yield found

    monkeypatch.setattr(supply, "pinned_prefetch", watched)
    monkeypatch.setattr(job, "check_first", lambda *_: dict(passed=True))
    # The codes of 102 patches take the room of 54, and some have to stay on the disk.
    room = pinned.private_bytes(1) + 50 * small.PATCH + job.BESIDE_THE_GRIDS
    memory = room + placement.HEADROOM
    monkeypatch.setattr(job, "job_memory", lambda: (memory, math.inf))
    host.settings[0] = config(grids="Q1")
    trained = host.start(RUN, "train", NAME)
    assert len(seen) == 30 and set(seen) == {True, False}
    summary = read(trained / "summary.json")
    told = summary["dataset"]["features"]["packed"]
    assert told == dict(scheme="Q1", manifest_sha256=made["manifest_sha256"])
    # A checkpoint says that it comes from codes, and scores read the BF16 grids.
    host.to_drive(trained)
    host.settings[0] = config()
    with pytest.raises(ValueError):
        host.start("20261229T000002Z-00ab", "evaluate", NAME, RUN, "main")
    host.settings[0] = config(grids="Q1")
    scored = host.start(OTHER_RUN, "evaluate", NAME, RUN, "main")
    assert read(scored / "summary.json")["result"]


def time_windows(host, output, monkeypatch, *, job_seconds=3600.0):
    """``waiting.real`` on two windows of the small run. Returns the grids of all updates
    in their order: the name, whether it is mirrored, its bits and where it was."""
    output.mkdir()
    windows = (
        real.Window("usual", 5, 6, False, 1),
        real.Window("drawn", 15, 6, True, 1),
    )
    # The room is for 40 of the 102 patches of all grids.
    plan = real.Plan(windows, 40 * small.PATCH, 2, 2, 2, 1e6)
    for name, value in dict(
        Plan=lambda: plan,
        load=config,
        versions=job.versions,
        open_parts=job.open_parts,
        SharedDisk=job.SharedDisk,
        spawn_and_join=in_this_process,
        commit=job.commit,
        job_memory=lambda: (pinned.JOB_BYTES, math.inf),
        job_end=lambda: real.time.time() + job_seconds + real.SPARE_SECONDS,
    ).items():
        monkeypatch.setattr(real, name, value)
    monkeypatch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(output))
    seen = []
    prefetch = supply.pinned_prefetch

    def watched(examples, *arguments):
        for found in prefetch(examples, *arguments):
            sample, info = found[0], found[4]
            key = sample.name, is_mirrored(sample.row)
            seen.append((*key, sample.features.clone(), "disk_bytes" in info))
            yield found

    with monkeypatch.context() as patch:
        patch.setattr(supply, "pinned_prefetch", watched)
        patch.setattr("sys.argv", ["real"])
        real.main()
    return seen


def test_windows_of_the_run_are_timed_with_both_kinds_of_grids(
    host, tmp_path, monkeypatch
):
    _, bf16 = convert(host, tmp_path)
    output = tmp_path / "timing"
    learner, stats = real.Learner, []

    def learns(cfg, data, *arguments):
        stats.append(data.stats)
        return learner(cfg, data, *arguments)

    monkeypatch.setattr(real, "Learner", learns)
    seen = time_windows(host, output, monkeypatch)
    # Those of all views that train, and not of the views of a window.
    views = real.Views(job.versions())
    whole = views.statistics([views.view(row) for row in views.training_rows()[0]])
    assert len(stats) == 2 and all(same_statistics(found, whole) for found in stats)
    keys = list(bf16)  # the views as they are, and then mirrored
    coded = {key: restored("Q1", grid) for key, grid in bf16.items()}
    size = {"BF16": 1.0, "Q1": 17 / 32}
    kept = {
        kind: {
            keys[i]
            for i in fixed([bf16[k].nbytes * share for k in keys], 40 * small.PATCH)
        }
        for kind, share in size.items()
    }
    assert 0 < len(kept["BF16"]) < len(kept["Q1"]) < len(keys)

    rows = lines(output / real.ROWS)
    # Both warm up once, and then take turns.
    turns = [("BF16", 0), ("Q1", 0), ("Q1", 1), ("BF16", 1)]
    at = 0
    for window, first in (("usual", 5), ("drawn", 15)):
        order = list(islice(steps_of(config(), len(keys) // 2, first - 3), 8))
        wanted = [keys[s.view + len(keys) // 2 * s.mirrored] for s in order]
        parts = [("BF16", wanted[:2]), ("Q1", wanted[:2])]
        parts += [(kind, wanted[2:]) for kind, _ in turns]
        for kind, part in parts:
            for key, (name, flipped, grid, on_disk) in zip(
                part, seen[at:], strict=False
            ):
                assert (name, flipped) == key
                assert torch.equal(grid, (bf16 if kind == "BF16" else coded)[key])
                assert on_disk == (key not in kept[kind])
            at += len(part)

        mine = [row for row in rows if row["window"] == window]
        assert [(r["kind"], r["repeat"], r["number"]) for r in mine] == [
            (*turn, first + i) for turn in turns for i in range(6)
        ]
        drawn = [window == "drawn" and s.redrawn for s in order[2:]]
        assert [r["redrawn"] for r in mine] == 4 * drawn
        found = read(output / f"{window}.json")["turns"]
        assert [(t["kind"], t["repeat"]) for t in found] == turns
        for turn in found:
            sizes = [size[turn["kind"]] * bf16[key].nbytes for key in wanted[2:]]
            there = [key in kept[turn["kind"]] for key in wanted[2:]]
            read_ = sum(n for n, hit in zip(sizes, there, strict=True) if not hit)
            every = turn["all"]
            assert every["found_in_ram"]["updates"] == sum(there) / 6
            assert every["read_mb_per_update"] == pytest.approx(read_ / 6e6)
            assert every["moved_mb_per_update"] == pytest.approx(sum(sizes) / 6e6)
            assert (every["decode_seconds"]["mean"] > 0) == (turn["kind"] == "Q1")
            shares = (f"{k}_seconds" for k in ("wait", "decode", "compute"))
            assert sum(every[k]["mean"] for k in shares) == pytest.approx(
                every["seconds"]["mean"]
            )
            assert turn["steady"]["updates"] == 4
    assert at == len(seen) and any(r["redrawn"] for r in rows)
    summary = read(output / "summary.json")
    assert all(w["returncode"] == 0 for w in summary["windows"].values())


@pytest.mark.parametrize("fault", ["unfinished", "another scheme", "a changed file"])
def test_no_window_is_timed_from_codes_that_are_not_right(
    host, tmp_path, monkeypatch, fault
):
    convert(host, tmp_path)
    codes = tmp_path / "codes/Q1"
    if fault == "unfinished":
        (codes / "manifest.json").unlink()
    elif fault == "another scheme":
        told = read(codes / "manifest.json")
        told["identity"]["scheme"] = "Q2"
        (codes / "manifest.json").chmod(0o600)
        (codes / "manifest.json").write_text(json.dumps(told))
    else:
        for path in codes.rglob("grid.safetensors"):
            data = bytearray(path.read_bytes())
            data[-1] ^= 1
            path.chmod(0o600)
            path.write_bytes(data)
    with pytest.raises((FileNotFoundError, ValueError)):
        time_windows(host, tmp_path / "timing", monkeypatch)
    assert not list((tmp_path / "timing").iterdir())


def test_a_window_without_time_is_left_out(host, tmp_path, monkeypatch):
    convert(host, tmp_path)
    assert not time_windows(host, tmp_path / "timing", monkeypatch, job_seconds=30)
    windows = read(tmp_path / "timing/summary.json")["windows"]
    assert [w["left_out"] for w in windows.values()] == ["no time"] * 2


@pytest.mark.parametrize("name", ["e036-a", "e036-b", "e036-d", "e036-e"])
def test_a_condition_goes_the_whole_way_from_a_directory_of_its_own(
    host, name, monkeypatch, tmp_path
):
    output = host.start(RUN, "train", name)
    draws, talks = name != "e036-a", name in ("e036-d", "e036-e")
    report, summary = read(output / check.REPORT), read(output / "summary.json")
    # The way of the drawings is compared with the stored features before any of them.
    assert report["passed"] and len(report["stored_features"]) == 4
    assert summary["experiment"] == name and summary["config"]["draws_of"] == NAME
    trained = lines(output / "logs/version_0/metrics.jsonl")
    assert any(r["redrawn"] for r in trained) == draws == bool(host.encoder.sides)
    films = summary["result"]["film"], report["timing"]["film"]
    assert [f["films"] > 0 for f in films] == [draws, draws]
    assert all(row["tensors_without_gradient"] for row in trained) or draws

    # Not the views and the noise alone: the dropout went the same way as in E035.
    monkeypatch.setattr(job, "check_first", lambda *_: dict(passed=True))
    reference_run = "20261229T000002Z-00ab"
    reference = host.start(reference_run, "train", NAME)
    a, b = (torch.load(d / LAST, weights_only=True) for d in (output, reference))
    assert_same([a[k] for k in GENERATORS], [b[k] for k in GENERATORS])
    heads = {k for k in a["model"] if k.startswith("heads.")}
    assert a["model"].keys() - heads == b["model"].keys()
    assert bool(heads) == all("targets" in r for r in trained) == talks
    rows = lines(reference / "logs/version_0/metrics.jsonl")
    assert [[r["name"], r["flipped"]] for r in trained] == [
        [r["name"], r["flipped"]] for r in rows
    ]

    # Its checkpoint is that of no other condition, here or on Drive.
    host.encoder.sides.clear()
    host.to_drive(output)
    with pytest.raises(ValueError, match="another"):
        host.start("20261229T000003Z-00ab", "evaluate", NAME, RUN, "main")
    scored = host.start(OTHER_RUN, "evaluate", name, RUN, "main")
    assert host.asked[-1].endswith(f"/train/{name}-train/{RUN}")
    found = read(scored / "summary.json")
    assert found["result"].keys() == {REGISTERED.name} and found["experiment"] == name
    views = read(scored / REGISTERED.name / "match_006" / "views.json")
    assert {v["calls"].get("drawing", 0) for v in views} == {3 * draws}
    assert bool(host.encoder.sides) == draws
    # Every step of the scored scenes stays on the server, beside the outputs.
    for part in ("match_001", "match_006"):
        ends = sorted((scored / REGISTERED.name / part / "predictions").iterdir())
        kept = sorted((scored.parent / "estimates" / REGISTERED.name / part).iterdir())
        assert [p.name for p in kept] == [p.name for p in ends] and ends
        for path, end in zip(kept, ends, strict=True):
            steps = estimates.load(path).scenes
            scene = load_prediction(end, len(steps[0].ball))
            assert len(steps) == REGISTERED.steps + 1
            assert all(a.equal(b) for a, b in zip(steps[-1], scene, strict=True))
    said = scored / REGISTERED.name / "match_006" / "events"
    assert len(list(said.glob("*.npz"))) == (len(views) if heads else 0)
    for path in said.glob("*.npz"):
        with np.load(path) as found:
            assert found["logits"].shape == found["until"].shape
            assert found["hitter"].shape == (len(found["logits"]), 4)
    if not draws:
        for i, which in enumerate((("all",), ("geometry", "--beside", RUN))):
            with pytest.raises(SystemExit):
                host.start(f"20261229T00001{i}Z-00ab", "evaluate", name, RUN, *which)

    # The tables and the movies find out whose run it is.
    score, film_them = scorer(host, scored, tmp_path)
    result = score("tables")
    assert result["main"] == name and result["runs"].keys() == {name}
    assert ("描画せず" in result["notes"]["inputs"]) == (not draws)
    assert ("drawing_only" in result["notes"]) == draws
    text = (tmp_path / "tables/tables.md").read_text()
    assert f"# {name} の採点" in text and "差（主 − 相手" not in text
    if compare.LETTERS[name] in compare.UNTRAINED:
        # The real training was called off, so whatever says to be its run is not.
        with pytest.raises(ValueError, match="B: a run of what was not trained"):
            compare_conditions(host, tmp_path, "compared", scored)
        assert not (tmp_path / "compared").exists()
    else:
        beside = compare_conditions(host, tmp_path, "compared", scored)
        for part, found in beside["sets"].items():
            ball = found["main"]["scores"][name]["ball_m"]
            assert ball == result["sets"][part]["scores"][name]["ball_m"]
            assert found["around"]["scores"][name]["ball_m/shot"]["mean"] > 0
            assert found["said"]["scores"].keys() == ({name} if heads else set())
        assert beside["job"]["compared"] == 2 * 6
        assert beside["thresholds"].keys() == ({name} if heads else set())
        config_of = beside["runs"][name]["config"]
        assert [bool(config_of.get(k)) for k in ("events", "physics")] == [
            talks,
            name == "e036-e",
        ]
        assert not talks or config_of["events"]["decided"]
        text = (tmp_path / "compared/compare.md").read_text()
        assert (tmp_path / "compared/hands.png").stat().st_size > 1000
        assert ("### 打った人" in text) == bool(heads) and "## match_006\n" in text
        if pair := {"e036-a": "C − A", "e036-d": "D − C"}.get(name):
            c = host.start(
                "20261229T000004Z-00ab", "evaluate", NAME, reference_run, "all"
            )
            both = compare_conditions(host, tmp_path, "both", scored, c)
            beside_c(both, beside, name, pair)
            text = (tmp_path / "both/compare.md").read_text()
            assert f"| {pair} | " in text and "B は学習していないので測れない" in text
    movies_of = film_them(tmp_path / "tables", "movies")
    assert read(movies_of / "views.json")["run"]["config"]["name"] == name
    # E035 has registered the other samplers, too.
    summary = read(scored / "summary.json")
    save_json(summary | dict(config=config().record()), scored / "summary.json")
    with pytest.raises(ValueError, match="expected every registered sampler"):
        score("refused")


PAIR = "e036-ae"


def test_two_conditions_side_by_side_leave_the_outputs_of_two_runs(host, monkeypatch):
    """The check and the training of both in one job, a restart of both in another one,
    and an evaluation of each by itself. The weights are those of a job of its own."""
    memory, held = job.job_memory()
    more = memory + job.ANOTHER_CONDITION
    monkeypatch.setattr(job, "job_memory", lambda: (more, held))
    kept, written = [], torch.save

    def save(state, path):
        written(state, path)
        files = [
            p for p in host.runs.rglob("*") if p.suffix in (".ckpt", ".tmp", ".pt")
        ]
        kept.append((len(files), sum(p.stat().st_size for p in files)))

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", save)
        output = host.start(RUN, "train", PAIR)
    # The space that the job asked for at its start is what it has used, and no more.
    files, size = map(max, zip(*kept, strict=True))
    assert files == 2 * job.CHECKPOINTS
    needed = job.CHECKPOINTS * job.checkpoint_bytes(Study(PAIR))
    assert 0.7 * needed < size < needed
    report = read(output / check.REPORT)
    assert report["passed"] and report["config"]["name"] == "e036-e"
    assert report["recovery"]["places"].keys() == {"e036-e", "e036-a"}
    assert compared_checkpoints(report) == {"e036-e", "e036-a"}
    # Both were tried on the largest views, and the estimate has the time of both.
    tried = lines(output / check.ROWS)
    for row in tried:
        (other,) = row["beside"]
        waited = row["prefetch_wait_seconds"] + row["film_wait_seconds"]
        assert (other["name"], other["step"]) == (row["name"], row["step"])
        assert row["seconds"] > other["seconds"] > waited
        assert not other["redrawn"]
    assert not (output / "checkpoint.json").exists()

    monkeypatch.setattr(job, "check_first", lambda *_: dict(passed=True))
    for i, name in enumerate(("e036-e", "e036-a")):
        summary = read(output / name / "summary.json")
        assert summary["experiment"] == summary["config"]["name"] == name
        assert len(lines(output / name / "logs/version_0/metrics.jsonl")) == 30
        alone = host.start(f"20261229T00001{i}Z-00ab", "train", name)
        a, b = (torch.load(d / LAST, weights_only=True) for d in (output / name, alone))
        assert_same(a, b)

    # They go on together, and none of them without a word on where it began.
    whole = {name: output / name for name in ("e036-e", "e036-a")}
    ends = {k: torch.load(v / LAST, weights_only=True) for k, v in whole.items()}
    stopped_at(20, whole["e036-e"])
    stopped_at(10, whole["e036-a"])
    with pytest.raises(
        SystemExit, match="not at all: e036-e after 20, e036-a after 10"
    ):
        host.start("20261229T000020Z-00ab", "train", PAIR, "--resume", RUN)
    stopped_at(20, whole["e036-a"])
    with pytest.raises(FileNotFoundError):
        host.start("20261229T000021Z-00ab", "train", "e036-a", "--resume", RUN)
    assert host.asked[-1].endswith(f"/train/e036-a-train/{RUN}")
    after = "20261229T000022Z-00ab"
    other = host.start(after, "train", PAIR, "--resume", RUN)
    for name, end in ends.items():
        assert_same(torch.load(other / name / LAST, weights_only=True), end)

    with pytest.raises(FileNotFoundError):
        host.start("20261229T000023Z-00ab", "evaluate", "e036-a", after, "main")
    with pytest.raises(SystemExit):
        arguments = "evaluate", "e036-b", after, "main", "--trained-in", PAIR
        host.start("20261229T000024Z-00ab", *arguments)
    host.to_drive(other / "e036-a")
    for i, name in enumerate(ends):
        arguments = "evaluate", name, after, "main", "--trained-in", PAIR
        scored = host.start(f"20261229T00003{i}Z-00ab", *arguments)
        found = read(scored / "summary.json")
        assert found["experiment"] == name and found["source_run"] == after
        digest = read(other / name / "summary.json")["result"]["checkpoint_sha256"]
        assert found["source_sha256"] == digest
    # That of E came from the server, and that of A from its own directory on Drive.
    assert host.fetched[-2:] == ["checkpoint.json", LAST.name]
    assert host.asked[-1].endswith(f"/train/{PAIR}-train/{after}/e036-a")


@pytest.mark.parametrize(
    ("broken", "left", "where"),
    [("e036-a", "e036-e", "server"), ("e036-e", "e036-a", "Drive")],
)
def test_one_goes_on_alone_after_the_other_broke_down(
    broken, left, where, host, monkeypatch
):
    """As if it had been alone from the beginning, bit for bit."""
    monkeypatch.setattr(job, "check_first", lambda *_: dict(passed=True))
    whole = host.start(RUN, "train", left)
    step = Updater.step

    def breaks(self, *arguments, **options):
        if self.network.cfg.name == broken and self.done == 14:
            with torch.no_grad():
                next(self.network.parameters()).fill_(math.nan)
        return step(self, *arguments, **options)

    memory, held = job.job_memory()
    with monkeypatch.context() as patch:
        patch.setattr(Updater, "step", breaks)
        more = memory + job.ANOTHER_CONDITION
        patch.setattr(job, "job_memory", lambda: (more, held))
        with pytest.raises(SystemExit, match=f"{PAIR} ended early"):
            host.start(OTHER_RUN, "train", PAIR)
    pair = host.runs / OTHER_RUN / "result-files"
    assert read(pair / "failed.json")["failed"]
    assert read(pair / left / "checkpoint.json")["step"] == 10
    shutil.rmtree(pair / broken)
    if where == "Drive":
        host.to_drive(pair / left)

    after = "20261229T000002Z-00ab"
    line = "train", left, "--resume", OTHER_RUN, "--trained-in", PAIR
    output = host.start(after, *line)
    ends = (torch.load(d / LAST, weights_only=True) for d in (output, whole))
    assert_same(*ends)
    rows, others = (
        [
            {k: row[k] for k in ("step", "name", "draws", "train", "learning_rate")}
            for row in lines(d / "logs/version_0/metrics.jsonl")
        ]
        for d in (output, whole)
    )
    assert rows == others[10:] and len(rows) == 20
    summary = read(output / "summary.json")
    assert summary["experiment"] == left and summary["result"]["beside"] == []
    assert (summary["source_run"], summary["source_training"]) == (OTHER_RUN, PAIR)
    if where == "Drive":
        assert host.asked[-2].endswith(f"/train/{PAIR}-train/{OTHER_RUN}/{left}")
    # From here on it is a run like any other, and is found as one.
    stopped_at(20, output)
    again = host.start("20261229T000003Z-00ab", "train", left, "--resume", after)
    assert_same(*(torch.load(d / LAST, weights_only=True) for d in (again, whole)))


@pytest.mark.parametrize(
    "line",
    [
        ("train", "e036-a", "--trained-in", PAIR),  # without a run to go on with
        ("train", PAIR, "--resume", RUN, "--trained-in", PAIR),
        ("train", "e036-b", "--resume", RUN, "--trained-in", PAIR),
        ("train", "e036-e", "--resume", RUN, "--trained-in", "e036-e"),
    ],
)
def test_only_a_condition_of_the_pair_goes_on_from_it(line, host):
    with pytest.raises(SystemExit) as refused:
        host.start(OTHER_RUN, *line)
    assert refused.value.code == 2 and not host.asked


@pytest.mark.parametrize("resume", [(), ("--resume", RUN)])
def test_a_job_without_room_for_its_checkpoints_reads_nothing(
    resume, host, monkeypatch
):
    needed = job.CHECKPOINTS * job.checkpoint_bytes(Study("e036-e"))
    asked = []

    def usage(path):
        asked.append(path)
        return SimpleNamespace(free=needed - 1)

    monkeypatch.setattr(job.shutil, "disk_usage", usage)
    with pytest.raises(SystemExit, match="did not start: it needs .* are free"):
        host.start(OTHER_RUN, "train", "e036-e", *resume)
    run = host.runs / OTHER_RUN
    assert asked == [run] and "failed.json" in host.published
    assert {p.name for p in (run / "result-files").iterdir()} == {"failed.json"}
    # Not even the checkpoint of the earlier run.
    assert not host.asked


def scorer(host, scored, tmp_path):
    """The tables and the movies on the CPU, from the predictions alone."""
    world, patch = host.world, host.patch
    marks = dict(source="", contacts=[[4.0, "shot"]])
    clips = ("match_001-clip_009", "video_002-clip_000", "match_006-clip_024")
    contacts = dict(
        schema_version=1,
        version=small.contacts.VERSION,
        inputs_sha256=world.source.manifest_sha,
        clips=dict.fromkeys(clips, marks),
    )
    save_json(contacts, tmp_path / "contacts.json")
    body = mini_body(tmp_path)

    class Raised:
        """Post2, but it only lifts the ball by one metre."""

        def __init__(self, *_):
            self.body, self.body_sha256 = body, "sha"

        def __call__(self, raw, camera, pose, detector):
            refined = raw._replace(ball=raw.ball + torch.tensor([0.0, 0, 1]))
            return refined, body(refined)

    first = SimpleNamespace(
        digest="sha", read=lambda *_: torch.ones(2), rows=world.source.rows
    )
    replaced: dict[Any, dict[str, Any]] = {
        tables: dict(AllMatchInputs=lambda _: world.source),
        movies: dict(AllMatchInputs=lambda *_: world.source),
        small.tables: dict(
            Post2=Raised,
            VideoInputs=lambda _: world.earlier.match001,
            SkeletonStore=lambda *_: first,
            BallStore=lambda *_, version: first,
        ),
    }
    for module in (tables, movies):
        replaced[module]["Body"] = Mock(load=lambda *_: (body, "sha"))
    for module, values in replaced.items():
        for name, value in values.items():
            patch.setattr(module, name, value)
    common = dict(
        run=scored,
        root=world.root / "v1",
        frames=world.root / "nfs" / film.VERSION,
    )

    def call(module, paths, *more):
        options = [x for k, v in paths.items() for x in (f"--{k}", str(v))]
        patch.setattr("sys.argv", [module.__name__, *options, *more])
        module.main()

    def score(name, *more):
        output = tmp_path / name
        call(
            tables,
            common | dict(contacts=tmp_path / "contacts.json", output=output),
            *more,
        )
        return read(output / "tables.json")

    def film_them(source, name):
        output = tmp_path / name
        call(movies, common | dict(tables=source, videos=".", output=output))
        return output

    return score, film_them


def compare_without_drawings(host, tmp_path):
    """The other jobs of the same training, and the tables of them all."""
    trained = job.finished

    def longer(*arguments, more=1.0):
        """After 30 updates a drawing still changes next to nothing."""
        network, stats, saved = trained(*arguments)
        rng = torch.Generator().manual_seed(5)
        for p in network.parameters():
            p.add_(torch.randn(p.shape, generator=rng) * 0.05 * more)
        return network, stats, saved

    host.patch.setattr(job, "finished", longer)
    first = "20261229T000004Z-00ab"
    # With the only step that sees what the first one of any other sampler sees.
    host.patch.setattr(scope, "OTHERS", (OTHER, steps.ONE))
    scored = host.start(first, "evaluate", NAME, RUN, "all")
    pictures = len(host.encoder.sides)
    geometry = host.start(
        "20261229T000005Z-00ab", "evaluate", NAME, RUN, "geometry", "--beside", first
    )
    summary = read(geometry / "summary.json")
    assert summary["result"].keys() == {REGISTERED.name, GEOMETRY_ONLY.name}
    # Three drawings of every view, all by the registered sampler.
    assert len(host.encoder.sides) == pictures + 5 * 3
    look_at(host, geometry, host.encoder.scenes[pictures:])
    views = read(geometry / GEOMETRY_ONLY.name / "match_006/views.json")
    assert len(views) == 4 and all(len(v["steps"]) == 16 for v in views)
    for view in views:
        assert view["calls"]["network"] == 16 and view["calls"]["projection"] == 15
        assert (
            not view["calls"].get("drawing") and not view["calls"]["drawing attention"]
        )

    call = comparer(host, scored, geometry, tmp_path)
    seen = dict(
        estimates=geometry.parent / "estimates",
        events=scorable_events(host, tmp_path),
        moments=tmp_path / "drive" / LAST.name,
    )
    result = call("compared", **seen)
    assert result["repeated"]["same_bits"] and result["repeated"]["compared"] == 5
    assert result["before_any_drawing"]["same"]
    assert result["before_any_drawing"]["compared"] == 5 * 4
    names = [NAME, GEOMETRY_ONLY.name, OTHER.name, visual.AGAIN]
    assert [*result["labels"]] == names
    for part in ("match_001", "match_006"):
        found = result["sets"][part]
        assert found["scores"].keys() == set(names)
        assert found["scores"][NAME] == found["scores"][visual.AGAIN]
        assert found["differences"]["scores"].keys() == {
            visual.TOGETHER,
            f"{NAME} minus {OTHER.name}",
            f"{NAME} minus {visual.AGAIN}",
        }
        gain = found["differences"]["scores"][visual.TOGETHER]
        rows = result["steps"][part]
        assert [s["step"] for s in rows if s["drawing_read"]] == [5, 9, 13]
        gaps = {
            key: [s["main_minus_geometry_only"][key]["mean"] for s in rows]
            for key in PRIMARY
        }
        # The first steps are the same, and the last one is the scored scene.
        assert not any(gap for its in gaps.values() for gap in its[:4])
        assert all(all(its[4:]) for its in gaps.values())
        for key, its in gaps.items():
            assert its[-1] == pytest.approx(gain[key]["mean"], abs=1e-3)
        assert gain["id_switches"]["mean"] is not None
    assert result["job"]["compared"] == 4 * 2 * 6
    text = (tmp_path / "compared/visual.md").read_text()
    assert "ビット単位で同じ" in text and "Geometry だけ（Visual なし）" in text
    assert "3 指標 × 2 試合" in text and "予想（結果の前に決めた）が当たったか" in text
    steps_of_the_generations(result, tmp_path / "compared")
    again(functools.partial(call, **seen), tmp_path / "compared", "visual.json")
    refuse_other_estimates(call, seen, tmp_path)
    refuse_another_generation(call, geometry, tmp_path)
    rounded = functools.partial(longer, more=1.0001)
    host.patch.setattr(job, "finished", rounded)
    again_with_other_rounding(host, call, first, result, seen, tmp_path)
    host.patch.setattr(job, "finished", trained)
    beside_the_weights_on_the_way(host, call, result, seen, tmp_path)
    host.patch.setattr(scope, "OTHERS", (OTHER,))


def again_with_other_rounding(host, call, first, exact, seen, tmp_path):
    """The same generation in the later job, but not to the last bit."""
    geometry = host.start(
        "20261229T000006Z-00ab", "evaluate", NAME, RUN, "geometry", "--beside", first
    )
    more = seen | dict(estimates=geometry.parent / "estimates")
    result = call("rounded", geometry=geometry, **more)
    found = result["repeated"]
    assert not found["same_bits"] and 0 < found["largest"]["ball_m"] < 0.05
    files = {v["view"]: v for v in found["views"]}
    assert files[found["largest_in"]["ball_m"]]["ball_m"] == found["largest"]["ball_m"]
    # Within a job there is no such difference before a drawing.
    assert result["before_any_drawing"]["same"]
    for part, its in result["sets"].items():
        scores, before = its["scores"], exact["sets"][part]["scores"]
        assert scores[NAME] == before[NAME] != scores[visual.AGAIN]
        gain = its["differences"]["scores"][visual.TOGETHER]
        for key in PRIMARY:
            a, b = (scores[r][key]["mean"] for r in (visual.AGAIN, GEOMETRY_ONLY.name))
            assert gain[key]["mean"] == pytest.approx(a - b, abs=1e-9)
        if part in result["steps"]:
            last = result["steps"][part][-1]["main_minus_geometry_only"]
            assert last["ball_m"]["mean"] == pytest.approx(
                gain["ball_m"]["mean"], abs=1e-6
            )
    checks = read(tmp_path / "rounded/steps.json")["checks"]
    assert not checks["one_step"]["same_bits"]
    assert checks["one_step"]["limits"] == found["limits"] != steps.LIMITS
    for name in ("visual.md", "steps.md"):
        text = (tmp_path / "rounded" / name).read_text()
        assert "ビット単位では同じでない" in text and "許す差の中" in text
    assert found["largest_in"]["ball_m"].removesuffix(".npz") in text


def scorable_events(host, tmp_path):
    """The table of the training, with what only the scores of the contacts ask for."""
    doc = read(host.world.root / "v1/events.json")
    for clip in doc["clips"].values():
        clip["disorder"] = []
        clip["events"] = [e | dict(recorded_as="ai") for e in clip["events"]]
    save_json(doc, tmp_path / "table.json")
    return tmp_path / "table.json"


def steps_of_the_generations(result, output):
    """The file of the pages has the same errors as the tables, step by step."""
    pages = read(output / "steps.json")
    assert [*pages["generations"]] == [steps.MAIN, steps.GEOMETRY]
    assert pages["checks"]["one_step"]["compared"] == 5
    assert not any(pages["checks"]["before_any_drawing"]["largest"].values())
    assert "selfcorrect/steps.py" in result["code_sha256"]
    for part, found in pages["sets"].items():
        own = [v for v in pages["views"].values() if v["set"] == part]
        assert len(own) == found["views"] == result["sets"][part]["views"]
        for name, label in {
            steps.MAIN: NAME,
            steps.GEOMETRY: GEOMETRY_ONLY.name,
        }.items():
            scores = result["sets"][part]["scores"][label]
            for key in (*PRIMARY, "ball_px", "pelvis_px", "smpl22_px", "shake_px"):
                its = found["scores"][name][key]["mean"]
                assert len(its) == 17
                assert its[-1] == pytest.approx(scores[key]["mean"], rel=1e-5), key
        gaps = found["differences"][f"{steps.MAIN} minus {steps.GEOMETRY}"]
        assert not any(gaps["pelvis_m"]["mean"][:4])
        assert all(gaps["pelvis_m"]["mean"][4:])
        assert [x["step"] for x in found["with_a_drawing"][::3]] == [5, 9, 13]
    assert "歩ごとの推定" in (output / "steps.md").read_text()
    assert not (output / "rise.md").exists()


def refuse_other_estimates(call, seen, tmp_path):
    (file,) = (seen["estimates"] / REGISTERED.name / "match_001").iterdir()
    good = file.read_bytes()
    found = estimates.load(file)
    for change, message in (
        (lambda x: [*x[:-1], x[0]], "the estimates are not of this prediction"),
        (lambda x: [x[2], *x[1:]], "Other errors than those of the job"),
        (lambda x: x[1:], "other players or steps"),
    ):
        *others, last = change(found.scenes)
        estimates.save(file, others, last, found.slots)
        with pytest.raises(ValueError, match=message):
            call("refused", **seen)
    file.write_bytes(good)
    with pytest.raises(SystemExit):
        call("refused", estimates=seen["estimates"])
    assert not (tmp_path / "refused").exists()


def look_at(host, geometry, drawn):
    """What stays to look at. ``drawn`` has the scenes that the sampler drew."""
    names = [REGISTERED.name, GEOMETRY_ONLY.name]
    parts = dict(match_001=1, match_006=4)
    found = {}
    for sampler in names:
        for part, count in parts.items():
            files = [*(geometry.parent / "estimates" / sampler / part).iterdir()]
            assert len(files) == count
            for file in files:
                found[sampler, file.name] = seen = estimates.load(file)
                assert seen.s.tolist() == [i / 16 for i in range(17)]
                assert seen.slots == (True, False, True, False) or all(seen.slots)
                path = geometry / sampler / part / "predictions" / file.name
                frames = len(seen.scenes[0].ball)
                scene = load_prediction(path, frames)
                # The last step sees the end of the path as it will be.
                assert all(
                    a.equal(b) for a, b in zip(seen.scenes[-1], scene, strict=True)
                )
                for a, b in zip(seen.scenes[-2], scene, strict=True):
                    assert a.dtype == torch.float32 and torch.allclose(a, b, atol=1e-4)
                assert not torch.allclose(seen.scenes[0].ball, scene.ball)
    for (sampler, name), seen in found.items():
        # The first drawing is read by the fifth step.
        other = found[GEOMETRY_ONLY.name, name]
        same = [
            all(a.equal(b) for a, b in zip(x, y, strict=True))
            for x, y in zip(seen.scenes, other.scenes, strict=True)
        ]
        expected = [sampler == GEOMETRY_ONLY.name] * 13
        assert same == [True] * 4 + expected

    # The players are not to be seen in what goes to Drive.
    kept = {p.name for p in geometry.rglob("*") if p.is_dir()}
    assert kept == {*names, *parts, "predictions"} and not [*geometry.rglob("*.mp4")]
    listed = read(geometry / "pictures.json")
    assert len(listed) == 5
    for name, view in listed.items():
        directory = geometry.parent / "pictures" / view["set"] / name
        assert [f["step"] for f in view["drawn"]] == [4, 8, 12]
        for movie in view["drawn"]:
            path = directory / f"step-{movie['step']:02d}.mp4"
            assert path.stat().st_size == movie["bytes"] > 0
    # Bit for bit what the sampler has drawn, in its order.
    assert len(drawn) == len(host.frames_only.scenes) == 5 * 3
    for a, b in zip(drawn, host.frames_only.scenes, strict=True):
        assert all(x.equal(y) for x, y in zip(a, b, strict=True))


def beside_the_weights_on_the_way(host, call, alone, seen, tmp_path):
    whole = host.runs / RUN / "result-files"
    kept = host.world.root / "kept-checkpoints" / RUN
    kept.mkdir(parents=True)
    for step in (10, 20):  # they have left the server by now
        file = tmp_path / "drive" / RECOVERY[step // 10 % 2].name
        shutil.copy(file, kept / f"step-{step}.ckpt")
    shutil.copy(kept / "step-10.ckpt", kept / "step-15.ckpt")
    sha = {s: file_sha256(kept / f"step-{s}.ckpt") for s in (10, 15, 20)}
    count = 20

    def evaluate(step, digest):
        nonlocal count
        count += 1
        line = ("evaluate", NAME, RUN, "main", "--at", str(step), digest)
        return host.start(f"20261229T0000{count}Z-00ab", *line)

    halfway = evaluate(20, sha[20])
    summary = read(halfway / "summary.json")
    assert summary["updates"] == 20 and summary["source_sha256"] == sha[20]
    assert summary["result"].keys() == {REGISTERED.name}
    early = halfway.parent / "estimates"
    assert len([*(early / REGISTERED.name).rglob("*.npz")]) == 5
    with pytest.raises(ValueError, match="step-20.ckpt: .* not 0000"):
        evaluate(20, "0" * 64)
    with pytest.raises(ValueError, match="Update 10, not 15"):
        evaluate(15, sha[15])
    settings = whole / "config.json"
    before = settings.read_text()
    save_json(read(settings) | dict(commit="other"), settings)
    with pytest.raises(ValueError, match="step-20.ckpt: of abc, not other"):
        evaluate(20, sha[20])
    settings.write_text(before)

    host.patch.setattr(visual, "HALFWAY", 20)
    result = call("with-halfway", halfway=halfway)
    assert [*result["labels"]] == [*alone["labels"], "updates-20"]
    assert result["notes"].keys() - alone["notes"].keys() == {"halfway"}
    assert result["verdict"] == alone["verdict"]
    for part, found in result["sets"].items():
        before = alone["sets"][part]
        assert found["scores"].items() >= before["scores"].items()
        assert found["scores"]["updates-20"] != found["scores"][NAME]
        assert f"{NAME} minus updates-20" in found["differences"]["scores"]
    assert "途中の重み" in (tmp_path / "with-halfway/visual.md").read_text()
    with_steps = call("rise", halfway=halfway, halfway_estimates=early, **seen)
    assert with_steps["sets"] == result["sets"]
    rise = read(tmp_path / "rise/rise.json")
    assert len(rise["judged"]) == 4
    for part, found in rise["sets"].items():
        gaps = result["sets"][part]["differences"]["scores"][f"{NAME} minus updates-20"]
        scores = result["sets"][part]["scores"]
        for key in PRIMARY:
            cell = found["last"][key]
            assert cell["mean"] == pytest.approx(gaps[key]["mean"], rel=1e-4)
            assert cell["before"] == pytest.approx(scores["updates-20"][key]["mean"])
            assert cell["after"] == pytest.approx(scores[NAME][key]["mean"])
    assert "20,000 更新の重みより悪いか" in (tmp_path / "rise/rise.md").read_text()
    # The last weights do not pass for those on the way.
    host.patch.setattr(visual, "HALFWAY", 25)
    with pytest.raises(ValueError, match="other settings, versions or weights"):
        call("refused", halfway=halfway)


def comparer(host, scored, geometry, tmp_path):
    scorer(host, scored, tmp_path)  # the contacts, and what stands for the body
    for name, value in dict(
        AllMatchInputs=lambda _: host.world.source,
        Body=Mock(load=lambda *_: (mini_body(tmp_path), "sha")),
        BESIDE=(OTHER,),
        LABELS=visual.LABELS | {OTHER: "none"},
    ).items():
        host.patch.setattr(visual, name, value)

    def call(name, **more):
        options = dict(
            run=scored,
            geometry=geometry,
            root=host.world.root / "v1",
            frames=host.world.root / "nfs" / film.VERSION,
            contacts=tmp_path / "contacts.json",
            output=tmp_path / name,
        )
        options |= more
        named = {k.replace("_", "-"): str(v) for k, v in options.items()}
        arguments = [x for k, v in named.items() for x in (f"--{k}", v)]
        host.patch.setattr("sys.argv", ["visual", *arguments])
        visual.main()
        return read(tmp_path / name / "visual.json")

    return call


def refuse_another_generation(call, geometry, tmp_path):
    """The same sampler came out otherwise, or the weights are others."""
    place = geometry / REGISTERED.name / "match_001/predictions"
    (file,) = place.iterdir()
    good = file.read_bytes()
    with np.load(file) as arrays:
        scene = dict(arrays)
    for key, by, message in (
        # Not too far away, but the job has scored something else.
        ("ball_3d", 0.04, "Other errors than those of the job"),
        ("ball_3d", 0.06, "registered sampler again: not those"),
        ("player_position", 0.06, "registered sampler again: not those"),
    ):
        moved = scene[key] + np.array([by, 0, 0], np.float32)
        np.savez(file, **scene | {key: moved})
        with pytest.raises(ValueError, match=message):
            call("refused")
    file.write_bytes(good)

    path = geometry / GEOMETRY_ONLY.name / "match_006/views.json"
    before = path.read_text()
    views = read(path)
    views[0]["steps"][3]["metrics"]["ball_m"] += 0.006
    save_json(views, path)
    with pytest.raises(ValueError, match="first 4 steps: not those"):
        call("refused")
    path.write_text(before)

    path = geometry / "summary.json"
    before = path.read_text()
    save_json(read(path) | dict(source_sha256="0" * 64), path)
    with pytest.raises(ValueError, match="only-every-4: another checkpoint"):
        call("refused")
    path.write_text(before)
    assert not (tmp_path / "refused").exists()


def compare_conditions(host, tmp_path, name, *scored, **others):
    """The comparison of the conditions, with the evaluations ``scored`` alone."""
    world, patch = host.world, host.patch
    table = scorable_events(host, tmp_path)
    patch.setattr(compare, "AllMatchInputs", lambda _: world.source)
    patch.setattr(compare, "Body", Mock(load=lambda *_: (mini_body(tmp_path), "sha")))
    options = dict(
        root=world.root / "v1",
        frames=world.root / "nfs" / film.VERSION,
        events=table,
        output=tmp_path / name,
        **others,
    )
    more = [x for k, v in options.items() for x in (f"--{k}", v)]
    patch.setattr("sys.argv", [str(x) for x in ("compare", "--runs", *scored, *more)])
    compare.main()
    return read(tmp_path / name / "compare.json")


def beside_c(both, alone, name, pair):
    """C beside the condition ``name`` changes none of its values, and gives ``pair``."""
    first, second = (NAME, name) if pair == "C − A" else (name, NAME)
    assert both["runs"].keys() == {NAME, name} and both["job"]["compared"] == 2 * 2 * 6
    assert both["not_compared"].keys() == {*alone["not_compared"]} - {pair}
    # C says nothing of the contacts, so there is nothing to compare in that.
    assert both["thresholds"] == alone["thresholds"]
    for part, found in both["sets"].items():
        own = alone["sets"][part]
        assert found["said"] == own["said"] and not found["said"]["differences"]
        for table, key in (("main", "ball_m"), ("around", "ball_m/shot")):
            scores = found[table]["scores"]
            assert scores.keys() == {NAME, name}
            assert scores[name] == own[table]["scores"][name]
            assert found[table]["differences"].keys() == {pair}
            gain = found[table]["differences"][pair][key]
            # After so few updates the averaged weights of A and C score the same. That the
            # sign is right for other values is tested with those of ``test_compare``.
            assert gain["mean"] == pytest.approx(
                scores[first][key]["mean"] - scores[second][key]["mean"]
            )


def tabulate(host, scored, tmp_path, main):
    score, film_them = scorer(host, scored, tmp_path)
    result = score("tables")
    own = host.settings[0].name
    assert result["main"] == own and not result["smoke"]
    source = result["runs"][own]
    assert (source["training_commit"], source["evaluation_commit"]) == ("abc", "def")
    sets = result["sets"]
    assert {k: v["views"] for k, v in sets.items()} == {
        "match_001": 1,
        "match_006": 4,
        small.tables.FIRST: 3,
        small.tables.ADDED: 1,
    }
    for part in ("match_001", "match_006"):
        scores = sets[part]["scores"]
        assert scores.keys() == {own, OTHER.name}
        # The GPU job has scored the same scenes the same way.
        for key in (*PRIMARY, "ball_px", "pelvis_px", "smpl22_px"):
            assert scores[own][key]["mean"] == pytest.approx(
                main[part]["errors"][key], rel=1e-4
            )
        for key in ("shake_px", "id_switches", "smpl22_accel_mm"):
            assert scores[own][key]["mean"] is not None
        teacher = "shake_teacher_px"
        assert scores[own][teacher] == scores[OTHER.name][teacher]
        gain = sets[part]["differences"]["scores"][f"{own} minus {OTHER.name}"]
        assert gain["ball_m"]["mean"] == pytest.approx(
            scores[own]["ball_m"]["mean"] - scores[OTHER.name]["ball_m"]["mean"]
        )
        assert result["cost"][own][part]["seconds"] == main[part]["seconds"]
        assert len(result["cost"][own][part]["steps"]) == 16
    assert "描いた映像だけ" in result["notes"]["drawing_only"]
    assert result["job"]["compared"] == 2 * 2 * 6
    again(score, tmp_path / "tables")
    beside_the_earlier_ones(host, score, result, tmp_path)
    draw_the_views(host, film_them, result, tmp_path)

    # Which of two partners comes first in the prediction changes no error.
    (file,) = (scored / REGISTERED.name / "match_001/predictions").iterdir()
    with np.load(file) as arrays:
        scene = dict(arrays)
    order = [1, 0, 3, 2]
    swapped = {
        k: v if k == "ball_3d" else v[order] if len(v) == 4 else v[:, order]
        for k, v in scene.items()
    }
    np.savez(file, **swapped)
    found = score("swapped")["sets"]["match_001"]
    assert (
        found["names"][own]["sides_reordered"]
        == 2 - (sets["match_001"]["names"][own]["sides_reordered"])
    )
    for key, cell in sets["match_001"]["scores"][own].items():
        assert found["scores"][own][key]["mean"] == pytest.approx(cell["mean"]), key

    # The full run is not the trial.
    with pytest.raises(ValueError, match="other settings, versions or weights"):
        score("refused", "--smoke")
    # Other settings, another checkpoint of the averages, or a missing view.
    path = scored / "summary.json"
    good = path.read_text()
    for change in (
        dict(generation_weights="ema 0.9999"),
        dict(config=config(updates=31).model_dump(mode="json")),
        dict(dataset=json.loads(good)["dataset"] | dict(frames={})),
        dict(dataset=json.loads(good)["dataset"] | dict(smoke=True)),
    ):
        save_json(json.loads(good) | change, path)
        with pytest.raises(ValueError, match="other settings, versions or weights"):
            score("refused")
    # The errors of the job, from other predictions than these.
    doc = json.loads(good)
    doc["result"][OTHER.name]["match_006"]["errors"]["pelvis_px"] *= 1.001
    save_json(doc, path)
    with pytest.raises(ValueError, match="Other errors than those of the job"):
        score("refused")
    assert not (tmp_path / "refused").exists()
    path.write_text(good)
    next((scored / OTHER.name).rglob("*.npz")).unlink()
    with pytest.raises(ValueError, match="expected its"):
        score("refused")


def again(score, output, name="tables.json"):
    """A second call keeps what the same files made, and nothing else."""
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in output.iterdir()}
    score(output.name)
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before}
    path = output / name
    doc = read(path)
    save_json(doc | dict(contacts_sha256="0" * 64), path)
    with pytest.raises(ValueError, match="is there, with other contacts_sha256"):
        score(output.name)
    path.write_bytes(before[path][0])


def beside_the_earlier_ones(host, score, alone, tmp_path):
    """E005 and E029 on match_001, at the same times. They change no other number."""
    names = small.E005, small.E029
    earlier = [
        str(small.saved_earlier(host.world, n, tmp_path / "earlier" / n)) for n in names
    ]
    options = ["--reference", *earlier, "--data", "d", "--skeletons", "s"]
    result = score("both", *options, "--balls", "b", "--weights", "w")
    corrected = f"{small.E029} after post2"
    assert "ViT-G" in result["notes"]["reference"]
    assert "reference" not in alone["notes"]
    for part, found in result["sets"].items():
        before = alone["sets"][part]
        others = {*names, corrected} if part == "match_001" else set()
        assert found["scores"].keys() == before["scores"].keys() | others
        for name, cells in before["scores"].items():
            assert found["scores"][name] == cells
        assert found.get("shown") == before.get("shown")
    scores = result["sets"]["match_001"]["scores"]
    for name in (*names, corrected):
        for key in (*PRIMARY, "ball_px", "smpl22_px", "shake_px", "smpl22_accel_mm"):
            assert scores[name][key]["mean"] is not None, (name, key)
    assert scores[corrected]["ball_m"] != scores[small.E029]["ball_m"]
    assert scores[corrected]["pelvis_m"] == scores[small.E029]["pelvis_m"]

    text = (tmp_path / "both/tables.md").read_text()
    first, second = text.split("## match_006\n")
    for name in (*names, corrected):
        value = scores[name]["ball_m"]["mean"]
        assert f"| {name} | {value:.3f} |" in first and name not in second
    assert "通し確認" not in text


def draw_the_views(host, film_them, result, tmp_path):
    """Every view that the tables name, once, over the pixels that the model saw."""
    output = film_them(tmp_path / "tables", "movies")
    named = {
        f"{v['clip']}-{v['camera']}"
        for part in ("match_001", "match_006")
        for views in result["sets"][part]["shown"].values()
        for v in views
    }
    assert {p.name for p in output.iterdir() if p.is_dir()} == named
    for name in named:
        assert {p.name for p in (output / name).iterdir()} == {"input.mp4", "court.mp4"}
    reasons = read(output / "views.json")["views"]
    assert sum(map(len, reasons.values())) == sum(
        len(views)
        for part in ("match_001", "match_006")
        for views in result["sets"][part]["shown"].values()
    )
    text = (output / "index.md").read_text()
    assert all(name in text for name in named)
    with host.patch.context() as patch:
        patch.setattr(movies, "draw", Mock(side_effect=AssertionError("drawn twice")))
        film_them(tmp_path / "tables", "movies")

    # Tables of other predictions, and a video with other pixels.
    path = tmp_path / "tables/tables.json"
    good = path.read_text()
    doc = json.loads(good)
    changed = doc["predictions_sha256"][doc["main"]]
    changed.update(dict.fromkeys(changed, "0" * 64))
    save_json(doc, path)
    with pytest.raises(ValueError, match="not the tables of this run"):
        film_them(path.parent, "refused")
    path.write_text(good)

    def brighter(self, row, table):
        return picture(row) + np.uint8(1)

    with host.patch.context() as patch:
        patch.setattr(AllMatchInputs, "decode", brighter)
        with pytest.raises(ValueError, match="not the pixels that the model saw"):
            film_them(path.parent, "refused")
    assert not (tmp_path / "refused").exists()


def test_the_trial_goes_the_whole_way_with_few_views_and_leaves_no_weights(
    host, tmp_path
):
    output = host.start(RUN, "smoke")
    report, summary = read(output / check.REPORT), read(output / "summary.json")
    assert report["passed"] and not report["recovery"]["failed"]
    name = "e035-smoke"
    assert summary["experiment"] == report["config"]["name"] == name
    # The longest doubles are its view closest to 301 times, too.
    assert [r["name"] for r in report["stored_features"][::2]] == [
        "match_002-clip_005-cam0",
        "match_002-clip_000-cam0",
        "video_000-clip_001-cam0",
    ]
    trained = lines(output / "logs/version_0/metrics.jsonl")
    assert len(trained) == summary["config"]["updates"] == 80
    clips = {row["name"] for row in trained}
    # The longest and the shortest one of all are among its 8 of the 11 views.
    assert len(clips) == 8
    assert {f"match_002-clip_00{i}-cam0" for i in (0, 5)} < clips
    assert {row["flipped"] for row in trained} == {True, False}
    # Some grids came from the disk while it trained, and some were in RAM.
    assert 0 < sum("disk_bytes" in row for row in trained) < len(trained)

    scored = read(output / "evaluation/summary.json")
    assert scored["source_run"] == RUN and scored["experiment"] == name
    samplers = (REGISTERED.name, "steps-8-draw-middle")
    assert tuple(scored["result"]) == samplers
    for sampler in samplers:
        views = {k: v["views"] for k, v in scored["result"][sampler].items()}
        assert views == {"match_001": 1, "match_006": 2}
    # Its tables say what it is, and only those who ask for the trial get them.
    score, _ = scorer(host, output / "evaluation", tmp_path)
    found = score("trial", "--smoke")
    assert found["smoke"] and found["main"] == name
    assert found["sets"]["match_006"]["views"] == 2
    before_any_table = (tmp_path / "trial/tables.md").read_text().split("## ")[0]
    assert "どの数値にも意味はない" in before_any_table
    with pytest.raises(ValueError, match="expected|other settings"):
        score("refused")

    # Then the disk alone, with files that nothing has read before.
    rounds = read(output / "reading.json")["rounds"]
    assert [r["way"] for r in rounds] == ["ahead", "one by one"]
    assert all(r["bytes"] > 0 and r["busy_mb_per_s"] > 0 for r in rounds)

    assert not list(output.rglob("*.ckpt"))
    assert host.archives == [scope.RecordsOnly]
    # Its identity and its settings are those of no other job.
    data = Views(host.world.root / "v1")
    real = data.identity(versions.Grids(data, config()))
    assert {k for k in real if real[k] != summary["dataset"][k]} == {"smoke"}
    assert summary["config"] != host.settings[0].model_dump(mode="json")


@pytest.mark.parametrize("broken", ["reading_speed", "evaluation"])
def test_the_trial_keeps_one_of_its_last_stages_without_the_other(
    broken, host, monkeypatch, tmp_path
):
    inside = dict(reading_speed="measure", evaluation="generate")[broken]
    monkeypatch.setattr(job, inside, Mock(side_effect=RuntimeError("mat2 is on cpu")))
    with pytest.raises(SystemExit, match=f"the trial failed, .*'{broken}': 1}}"):
        host.start(RUN, "smoke")
    output = tmp_path / "runs" / RUN / "result-files"
    assert (output / "reading.json").exists() == (broken == "evaluation")
    scored = output / "evaluation/summary.json"
    assert scored.exists() == (broken == "reading_speed")
    # After a failure nobody else sends them.
    kept = {"evaluation"} if broken == "reading_speed" else {"reading.json"}
    assert {"summary.json", "check.json", "logs", "failed.json", *kept} <= set(
        host.published
    )
    assert broken in read(output / "failed.json")["reason"]
    assert not list(output.rglob("*.ckpt"))


def test_the_speed_is_that_of_files_that_nothing_has_read(host, monkeypatch):
    read_from = []

    class Watched(small.SharedDisk):
        def fill(self, path, view, offset, **options):
            if len(view) > 1000 or path.name == film.FILE:
                read_from.append((path, offset))
            return super().fill(path, view, offset, **options)

    monkeypatch.setattr(reading, "ROUNDS", (("ahead", 3000), ("one by one", 3000)) * 2)
    data, cfg = Views(host.world.root / "v1"), host.settings[0]
    rows, val = data.training_rows()
    ram = job.PLANNED - job.BESIDE_THE_GRIDS
    known = {"match_002-clip_001-cam0.npz"}
    order = list(reading.left_on_disk(cfg, rows, val, ram, known))
    names = [rows[s.view]["file"] for s in order]
    assert len(set(names)) == len(names) and not known & set(names)
    # The longest view is in RAM in the run, as it is and mirrored.
    assert "match_002-clip_000-cam0.npz" not in names
    assert [s.done for s in order] == sorted(s.done for s in order)

    found = reading.measure(cfg, data, ram, known, Watched(), CPU)
    assert [r["way"] for r in found] == ["ahead", "one by one"] * 2
    assert len(set(read_from)) == len(read_from) > 0
    used = order[: sum(r["files"] - r["film"]["films"] for r in found)]
    drawn = sum(r["film"]["films"] for r in found)
    assert drawn == sum(s.redrawn for s in used) > 0
    for r in found:
        frames = [
            rows[s.view]["frames"] for s in used[: r["files"] - r["film"]["films"]]
        ]
        used = used[len(frames) :]
        grids = sum((n + 1) // 2 * small.PATCH for n in frames)
        assert r["bytes"] == grids + r["film"]["bytes"]
        assert r["buffers"] == 8 and r["readers"] == 16

    with pytest.raises(ValueError, match="No unread view left"):
        reading.measure(cfg, data, ram, set(names), Watched(), CPU)


def test_the_check_leaves_no_trace_in_the_run(host, monkeypatch):
    checked = host.start(RUN, "train", NAME)
    monkeypatch.setattr(job, "check_first", lambda *_: dict(passed=True))
    plain = host.start("20261229T000001Z-00ab", "train", NAME)
    a, b = (torch.load(d / LAST, weights_only=True) for d in (checked, plain))
    assert a.keys() == b.keys()
    for key in ("model", "averages", "rng", "dropout_rng", "optimizer"):
        assert_same(a[key], b[key])


def assert_same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_same(a[key], b[key])
    elif isinstance(a, list | tuple):
        for x, y in zip(a, b, strict=True):
            assert_same(x, y)
    elif isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    else:
        assert a == b


def stopped_at(step, whole):
    """As if the job had ended after 10 or 20 updates."""
    path = whole / RECOVERY[step // 10 % 2]
    state = torch.load(path, weights_only=True)
    assert state["step"] == step
    manifest = read(whole / "checkpoint.json")
    digest = job.file_sha256(path)
    (whole / "checkpoint.json").write_text(
        json.dumps(dict(manifest, step=step, file=path.name, sha256=digest))
    )


@pytest.mark.parametrize("place", ["server", "Drive"])
def test_a_job_goes_on_from_the_files_of_another_one(place, host, monkeypatch):
    whole = host.start(RUN, "train", NAME)
    last = torch.load(whole / LAST, weights_only=True)
    stopped_at(20, whole)
    if place == "Drive":
        host.to_drive(whole)
    other = host.start(OTHER_RUN, "train", NAME, "--resume", RUN)
    # The first job had passed the check. The features are compared by every job.
    report = read(other / check.REPORT)
    assert report["passed"] and "timing" not in report
    assert [r["flipped"] for r in report["stored_features"]] == [False, True] * 2
    assert_same(torch.load(other / LAST, weights_only=True), last)
    assert (len(host.fetched) > 0) == (place == "Drive")


def test_another_commit_does_not_go_on_and_reads_no_grids(host, monkeypatch, tmp_path):
    stopped_at(20, host.start(RUN, "train", NAME))
    monkeypatch.setattr(job, "commit", lambda: "def")
    monkeypatch.setattr(job, "place", lambda *_, **__: pytest.fail("read"))
    with pytest.raises(SystemExit, match="did not go on: .* another commit: abc"):
        host.start(OTHER_RUN, "train", NAME, "--resume", RUN)
    output = tmp_path / "runs" / OTHER_RUN / "result-files"
    assert read(output / "failed.json")["failed"]
    assert "failed.json" in host.published


@pytest.mark.parametrize("arguments", [[], ["--resume", RUN]])
@pytest.mark.parametrize("harm", ["mirrored", "values", "crash"])
def test_other_features_than_the_stored_ones_stop_every_job(
    harm, arguments, host, monkeypatch, tmp_path
):
    if arguments:
        stopped_at(20, host.start(RUN, "train", NAME))
        host.published.clear()
    monkeypatch.setattr(job, "place", lambda *_, **__: pytest.fail("read"))
    if harm == "mirrored":

        class Turned(Film):
            def __call__(self, order):
                return super().__call__(
                    s._replace(mirrored=not s.mirrored) for s in order
                )

        monkeypatch.setattr(host.module, "Film", Turned)
    elif harm == "values":
        host.extraction.scale = 1.02
    else:
        monkeypatch.setattr(job, "compare", Mock(side_effect=MemoryError("too large")))
    message = "too large" if harm == "crash" else "stored features: match_002-clip_005"
    with pytest.raises(SystemExit, match=f"did not start: .*{message}"):
        host.start(OTHER_RUN, "train", NAME, *arguments)
    output = tmp_path / "runs" / OTHER_RUN / "result-files"
    report = read(output / check.REPORT)
    assert not report["passed"]
    assert {check.REPORT, "failed.json"} <= set(host.published)
    if harm != "crash":
        assert [r["passed"] for r in report["stored_features"]] == [False] * 4
        found = report["stored_features"][0]["largest_relative_difference"]
        assert found > 1 if harm == "mirrored" else 0.01 < found < 0.03


@pytest.mark.parametrize(
    "harm", ["grids", "time", "restart", "checkpoint", "updates", "crash"]
)
def test_what_stops_a_run(harm, host, monkeypatch, tmp_path):
    message = {
        "grids": "did not get its grids: MemoryError: others took what was free",
        "time": "did not start: time: ",
        "restart": "did not start: restart: C: update 6",
        "checkpoint": "did not start: .*update 16 does not hold the state then: .*"
        "items differ .e035-selfcorrect: model",
        "updates": "set updates after the timing",
        "crash": "ended early",
    }[harm]
    if harm == "grids":
        full = Mock(side_effect=MemoryError("others took what was free"))
        monkeypatch.setattr(job, "place", full)
    if harm == "time":
        monkeypatch.setattr(check, "LIMIT_HOURS", 1e-9)
    if harm == "restart":
        broken = dict(failed=True, failures=["C: update 6 differs"])
        monkeypatch.setattr(job, "check_recovery", lambda *_: broken)
    if harm == "checkpoint":
        # The tensors themselves, which the next updates change in place.
        monkeypatch.setattr(saving, "copied", lambda states: states)
    if harm == "updates":
        host.settings[0] = config(updates=None)
        monkeypatch.setattr(job, "place", lambda *_, **__: pytest.fail("read"))
    if harm == "crash":
        monkeypatch.setattr(job, "check_first", lambda *_: dict(passed=True))
        monkeypatch.setattr(job, "train", Mock(side_effect=MemoryError))
    else:
        monkeypatch.setattr(job, "run_the_training", lambda *_: pytest.fail("ran"))
    error = ValueError if harm == "updates" else SystemExit
    with pytest.raises(error, match=message):
        host.start(RUN, "train", NAME)
    output = tmp_path / "runs" / RUN / "result-files"
    assert not (output / "summary.json").exists()
    if harm != "updates":
        assert "failed.json" in host.published
        assert read(output / "failed.json")["failed"]
        # The whole check, also when it is the reason.
        assert check.REPORT in host.published
        report = read(output / check.REPORT)
        assert len(report["stored_features"]) == 4
        assert report["passed"] == (harm == "crash")
    if harm == "checkpoint":
        for row in report["recovery"]["checkpoints"]:
            of = {name.split(": ")[1].split(".")[0] for name in row["different"]}
            assert of == {"model", "optimizer", "averages"}


def test_the_views_and_their_mirrored_ones_share_nothing_but_the_scene(host):
    world = host.world
    data = Views(world.root / "v1", world.source)
    train, val = data.training_rows()
    count = len(train) // 2
    assert [is_mirrored(r) for r in train] == [False] * count + [True] * count
    assert not any(is_mirrored(r) for r in val)
    grids = versions.Grids(data, config())
    with ExitStack() as resources:
        prepared = small.placement.place(
            data,
            grids,
            small.SharedDisk(1e6),
            CPU,
            resources,
            start=0.0,
            gpu=0,
            ram=pinned.private_bytes(1) + 60 * small.PATCH,
            buffers=4,
        )
        with prepared.worker(CPU) as (opened, _):
            assert opened.staging is not None and len(opened.staging.slots) == 4
            assert {e.disk is None for e in opened.train} == {True, False}
            for plain, mirrored in zip(
                opened.train[:count], opened.train[count:], strict=True
            ):
                assert plain.name == mirrored.name
                x, y = (e.target().ball for e in (plain, mirrored))
                assert torch.equal(x * torch.tensor([-1, 1, 1]), y)
                one, other = (e.loaded().features for e in (plain, mirrored))
                stored = [world.root / "nfs" / v / plain.name for v in (PLAIN, FLIPPED)]
                assert all(p.is_dir() for p in stored)
                assert one.shape == other.shape
            # The statistics count both, so the court has no left and right.
            assert opened.stats is not None
            assert abs(float(opened.stats.mean.ball[0])) < 1e-5
            assert opened.identity["frames"]["version"] == film.VERSION
