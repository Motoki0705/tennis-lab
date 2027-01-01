"""The fixed network with decoded features, from a training and two evaluations on."""

import copy
import shutil
from typing import Any

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.compression import (
    devices,
    fixed,
    fixed_tables,
    regions,
    restored,
)
from src.tasks.mono_scene_fm.selfcorrect import estimates, job
from src.tasks.mono_scene_fm.selfcorrect.config import NAME
from src.tasks.mono_scene_fm.selfcorrect.score import GEOMETRY_ONLY, REGISTERED
from src.utils.io import load_json, save_json
from tests.integration.tasks.mono_scene_fm.selfcorrect.test_job import (
    RUN,
    host,
    world,
)
from tests.integration.tasks.mono_scene_fm.selfcorrect.test_lasting_job import changed

__all__ = ["changed", "host", "world"]  # the fixtures
MAIN, GEOMETRY = "20261231T000000Z-00ab", "20261231T000001Z-00ab"
OWN = "20270101T000000Z-00ab"
EARLIER = "--predictions", MAIN, "--estimates", GEOMETRY
LOSSLESS = "QL-zstd1-bytes-channel"
SAMPLERS = REGISTERED, GEOMETRY_ONLY


def decoded(name, grid, steps=None):
    """Here Q1 loses nothing, and Qf a lot. The grids have other sizes than the real."""
    if name == "Q1":
        return grid
    if name == "Qf":
        rng = torch.Generator().manual_seed(1)
        noise = torch.randn(grid.shape, generator=rng)
        return (grid.float() * (1 + 0.2 * noise)).bfloat16()
    return restored.restored(name, grid, steps)


@pytest.fixture
def start(changed):
    """The jobs before this one, and the way to start it."""
    host = changed
    host.start(RUN, "train", NAME)
    host.start(MAIN, "evaluate", NAME, RUN, "main")
    host.start(GEOMETRY, "evaluate", NAME, RUN, "geometry", "--beside", MAIN)
    replaced: dict[Any, dict[str, Any]] = {
        fixed: dict(
            restored=decoded,
            gpu_device=lambda: torch.device("cpu"),
            Body=job.Body,
            finished=job.finished,
            SharedDisk=job.SharedDisk,
        ),
        devices: dict(restored=decoded),
        # The grids of this world have two rows and three columns.
        regions: dict(GRID=(2, 3), CELL=256, FAR=1),
    }
    for module, values in replaced.items():
        for name, value in values.items():
            host.patch.setattr(module, name, value)

    def run(*names, number=0):
        with host.patch.context() as patch:
            patch.setattr(job, "main", fixed.main)
            return host.start(
                f"2027010{number + 1}T000000Z-00ab", RUN, *names, *EARLIER
            )

    host.run = run
    return host


def rows_of(output, label, sampler):
    rows = load_json(output / label / sampler.name / "match_001/views.json")
    return [{k: v for k, v in r.items() if k != "seconds"} for r in rows]


def test_what_loses_nothing_gives_the_stored_result(start, tmp_path):
    output = start.run("Q1", LOSSLESS, "Qf")
    summary = load_json(output / "summary.json")
    assert summary["generated"] == dict(Q0="Q0", Qf="Qf", Q1="Q1") | {"Q0-again": "Q0"}
    assert summary["lossless"] == [LOSSLESS] and summary["seconds"] > 0
    assert not (output / LOSSLESS).exists()  # its bits are the same, so nothing is new
    for sampler in SAMPLERS:
        usual = rows_of(output, "Q0", sampler)
        assert rows_of(output, "Q0-again", sampler) == usual
        assert rows_of(output, "Q1", sampler) == usual != rows_of(output, "Qf", sampler)
        assert [s["redrawn"] for s in usual[0]["steps"]].count(True) == (
            3 if sampler.visual else 0
        )
        # Every step stays on the server, and only the scene goes to Drive.
        kept = output.parent / "estimates" / "Qf" / sampler.name / "match_001"
        (path,) = kept.iterdir()
        assert len(estimates.load(path).scenes) == 17
        assert len([*(output / "Qf" / sampler.name).rglob("*.npz")]) == 1

    (probe,) = load_json(output / "probes.json")
    for part in ("earlier", "again"):
        for sampler in SAMPLERS:
            row = probe[part][sampler.name]
            assert row["same_bits"] and row["ball_m"] == row["mpjpe_mm"] == 0
    assert probe["earlier"][REGISTERED.name]["same_prediction"]
    assert probe["change"].keys() == probe["attention"].keys() == {"Q1", "Qf"}
    assert probe["change"]["Q1"].keys() == {"4", "8", "12"}
    none, some = (
        [r for step in probe["change"][k].values() for r in step.values()]
        for k in ("Q1", "Qf")
    )
    assert none and all(r["relative"] == [0, 0, 0] for r in none if "relative" in r)
    assert all(r["cosine"][2] > 0.9999 for r in none if "cosine" in r)
    assert any(r["relative"][0] > 0 for r in some if "relative" in r)
    its = {k: fixed_tables.flat(probe["attention"][k]) for k in ("Q1", "Qf")}
    assert its["Q1"].keys() == its["Qf"].keys()
    assert not any(its["Q1"].values()) and all(v > 0 for v in its["Qf"].values())
    # Two layers read the video, and the second one also the drawings after step 1.
    read = {tuple(k.split("/")[:3]) for k in its["Q1"]}
    assert read == {
        (str(s), "video", str(n)) for s in (1, 5, 9, 13) for n in (1, 2)
    } | {(str(s), "drawing", "2") for s in (5, 9, 13)}
    # Nothing is before the first layer, so there the queries are the same anyway.
    for key, value in its["Qf"].items():
        step, kind, layer, way, *token = key.split("/")
        if (kind, layer, way) == ("video", "1", "whole"):
            other = "/".join((step, kind, layer, "alone", *token))
            assert its["Qf"][other] == value
    check = load_json(output / "devices.json")
    assert check["Q1"]["difference_over_loss"] is None and check["Qf"]["same_bits"]
    the_tables_read_it(start, output, tmp_path)
    another_model_or_another_gpu_stops(start)


def the_tables_read_it(start, output, tmp_path):
    """Eleven clips, that are this one with errors of their own."""
    whole = tmp_path / "eleven"
    shutil.copytree(output, whole)
    worse = np.linspace(0.001, 0.004, 11)  # metres
    for label in ("Q0", "Q0-again", "Q1", "Qf"):
        for sampler in SAMPLERS:
            path = whole / label / sampler.name / "match_001/views.json"
            (row,) = load_json(path)
            rows = []
            for i in range(11):
                new = copy.deepcopy(row) | dict(clip=f"clip_{i:03d}")
                if label == "Q1" and sampler.visual:
                    new["metrics"]["ball_m"] += worse[i]
                    # The drawing before step 13 helps the pelvis less.
                    new["steps"][12]["metrics"]["pelvis_m"] += 3 * worse[i]
                rows.append(new)
            save_json(rows, path)
    (probe,) = load_json(whole / "probes.json")
    names = [f"clip_{i:03d}" for i in range(11)]
    camera = rows[0]["camera"]
    probes = [probe | dict(clip=c, view=f"{c}-{camera}") for c in names]
    save_json(probes, whole / "probes.json")

    with pytest.raises(ValueError, match="Expected 44 views of 11 clips"):
        fixed_tables.summarize(whole)
    start.patch.setitem(fixed_tables.SIZES, "match_001", (11, 11))
    result = fixed_tables.summarize(whole)
    labels = result["labels"]
    assert labels["Q0-again"]["lines"]["passed"]
    assert all(
        cell["mean"] == 0 and cell["ci95"] == [0, 0]
        for cell in labels["Q0-again"]["differences"].values()
    )
    ball = labels["Q1"]["differences"]["ball_m"]
    assert ball["mean"] == pytest.approx(0.0025) and ball["ci95"][1] < 0.005
    lines = labels["Q1"]["lines"]["lines"]
    assert lines["error/ball_m"]["passed"] and lines["gain/ball_m"]["passed"]
    lost = labels["Q1"]["gain_12_to_13_lost"]["pelvis_m"]
    assert lost["mean"] == pytest.approx(0.0075)
    assert not lines["gain/pelvis_m"]["passed"] and not labels["Q1"]["lines"]["passed"]
    # The same loss, against the generation without drawings at that step.
    after = labels["Q1"]["gain_over_none_lost"]
    assert after["13"]["pelvis_m"]["mean"] == pytest.approx(0.0075)
    assert after["14"]["pelvis_m"]["mean"] == after["5"]["pelvis_m"]["mean"] == 0
    assert after["end"]["ball_m"]["mean"] == pytest.approx(0.0025)
    steps = labels["Q1"]["differences_by_step"]
    assert [*steps[REGISTERED.name]] == [str(k + 1) for k in range(16)]
    found = {k: v["pelvis_m"]["mean"] for k, v in steps[REGISTERED.name].items()}
    assert found.pop("13") == pytest.approx(0.0075) and not any(found.values())
    assert not any(c["pelvis_m"]["mean"] for c in steps[GEOMETRY_ONLY.name].values())
    worst = labels["Q1"]["worst"]["ball_m"]
    assert [w["view"] for w in worst] == [f"{c}-{camera}" for c in names[:5:-1]]
    assert worst[0]["difference"] == pytest.approx(0.004)
    assert result["checks"]["same_prediction"] == result["checks"]["views"] == 11
    text = fixed_tables.markdown(result)
    assert "| Q1 |" in text and "不合格" in text and "注意の出力の差" in text


def rows_in(folder, part="match_006"):
    return load_json(folder / part / "views.json")


def without_clock(row):
    return {k: v for k, v in row.items() if k not in ("seconds", "peak_allocated")}


def test_match_006_stands_beside_the_stored_errors(start, tmp_path):
    output = start.run("Qf", "--held-out")
    stored = start.runs / GEOMETRY / "result-files"
    summary = load_json(output / "summary.json")
    assert summary["part"] == "match_006" and summary["watched"] == "Qf"
    assert summary["generated"] == dict(Q0="Q0", Qf="Qf")
    assert not [*output.rglob("match_001*")]  # and never both in one table
    probes = load_json(output / "probes.json")
    assert len(probes) == 4 and [bool(p["earlier"]) for p in probes] == [True] + 3 * [
        False
    ]
    assert all(r["same_bits"] for r in probes[0]["earlier"].values())
    assert not any(p["again"] for p in probes)
    assert all(p["change"].keys() == {"Qf"} for p in probes)
    assert ["attention" in p for p in probes] == [True, True, False, False]
    for sampler in SAMPLERS:
        its = rows_in(output / "Qf" / sampler.name)
        assert [f"{r['clip']}-{r['camera']}" for r in its] == [
            p["view"] for p in probes
        ]
        # The stored features have one view here, and the same errors as before.
        (again,) = rows_in(output / "Q0" / sampler.name)
        (before,) = (
            r
            for r in rows_in(stored / sampler.name)
            if (r["clip"], r["camera"]) == (again["clip"], again["camera"])
        )
        assert without_clock(again) == without_clock(before)
        assert before["metrics"] != its[0]["metrics"]
    job_and_stored = more_clips(output, stored, tmp_path)
    the_report_reads_them(start, *job_and_stored)

    # Within the limits of other rounding, but no longer what the stored errors are of.
    place = start.runs / GEOMETRY / "estimates" / REGISTERED.name / "match_006"
    path = place / f"{probes[0]['view']}.npz"
    with np.load(path) as found:
        arrays = dict(found)
    np.savez(path, **arrays | dict(ball_3d=arrays["ball_3d"] + 1e-4))
    with pytest.raises(ValueError, match="are not those of this job"):
        start.run("Qf", "--held-out", number=1)


def more_clips(output, stored, tmp_path):
    """Three of the first part and two that were added, each from one of this world."""
    clips = {f"video_002-clip_{i:03d}": "video_002-clip_000" for i in range(3)}
    clips |= {f"match_006-clip_{24 + i:03d}": "match_006-clip_024" for i in range(2)}
    folders = [tmp_path / "job", tmp_path / "stored"]
    for source, folder in zip((output, stored), folders, strict=True):
        shutil.copytree(source, folder)
    first = load_json(output / "probes.json")[0]["clip"]

    def repeated(rows):
        rows = [r for r in rows if r.get("camera", r.get("view", "")[-4:]) == "cam0"]
        return [
            copy.deepcopy(r)
            | dict(clip=new)
            | (dict(view=f"{new}-cam0") if "view" in r else {})
            for new, old in clips.items()
            for r in rows
            if r["clip"] == old
        ]

    probes = repeated(load_json(output / "probes.json"))
    probes.sort(key=lambda p: p["clip"] != first)
    order = [p["clip"] for p in probes]
    assert len(order) == 5 and probes[0]["earlier"]
    for probe in probes[1:]:
        probe["earlier"] = {}
    save_json(probes, folders[0] / "probes.json")
    for sampler in SAMPLERS:
        rows = repeated(rows_in(stored / sampler.name))
        save_json(rows, folders[1] / sampler.name / "match_006/views.json")
        mine = {r["clip"]: copy.deepcopy(r) for r in rows}
        for i, clip in enumerate(order):
            mine[clip]["metrics"]["ball_m"] += 0.001 * (i + 1)
            # It is further off than the line in the added clips alone.
            if clip.startswith("match_006"):
                mine[clip]["metrics"]["pelvis_m"] += 0.02 + 0.001 * i
        save_json(
            [mine[c] for c in order],
            folders[0] / "Qf" / sampler.name / "match_006/views.json",
        )
    return folders


def the_report_reads_them(start, whole, stored):
    with pytest.raises(ValueError, match="belong to a job on match_006"):
        fixed_tables.summarize(whole)
    with pytest.raises(ValueError, match="Expected 111 views of 37 clips"):
        fixed_tables.summarize(whole, stored)
    start.patch.setitem(fixed_tables.SIZES, "match_006", (5, 5))
    result = fixed_tables.summarize(whole, stored)
    its = result["labels"]["Qf"]
    assert its["differences"]["ball_m"]["mean"] == pytest.approx(0.003)
    first, added = result["parts"].values()
    assert (first["views"], added["views"]) == (3, 2)
    assert first["differences"]["pelvis_m"]["mean"] == 0
    assert first["lines"]["error/pelvis_m"]["within"]
    assert not added["lines"]["error/pelvis_m"]["within"]
    # The lines stand there, and decide nothing.
    assert "passed" not in str(result)
    text = fixed_tables.markdown(result)
    assert "報告だけ" in text and "| 5/5 |" in text and "| 4/5 |" in text
    assert "合格" not in text and "001 の val" not in text
    assert "Qf の描き直しに固定" in text

    path = stored / "summary.json"
    summary = load_json(path)
    save_json(summary | dict(source_sha256="0" * 64), path)
    with pytest.raises(ValueError, match="another source_sha256"):
        fixed_tables.summarize(whole, stored)
    save_json(summary, path)
    path = stored / REGISTERED.name / "match_006/views.json"
    rows = load_json(path)
    for row in rows:
        row["steps"][3]["metrics"]["ball_m"] += 1e-9
    save_json(rows, path)
    with pytest.raises(ValueError, match="other errors of"):
        fixed_tables.summarize(whole, stored)


def another_model_or_another_gpu_stops(start):
    """The stored scenes are of other weights, or one device decodes other numbers."""
    folder = start.runs / GEOMETRY / "estimates" / REGISTERED.name / "match_001"
    (path,) = folder.iterdir()
    with np.load(path) as found:
        arrays = dict(found)
    np.savez(path, **arrays | dict(ball_3d=arrays["ball_3d"] + 0.1))
    with pytest.raises(ValueError, match="not those of the evaluation"):
        start.run("Q1", number=1)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="match_001"):
        start.run("Q1", number=2)
    np.savez(path, **arrays)

    calls = []

    def another(name, grid, steps=None):
        calls.append(name)
        return grid * (1 + len(calls))

    start.patch.setattr(devices, "restored", another)
    with pytest.raises(ValueError, match="do not agree"):
        start.run("Q1", number=3)
