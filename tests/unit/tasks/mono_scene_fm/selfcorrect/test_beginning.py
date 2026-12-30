"""The look at the first updates of D, E and A beside those of E035."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

from src.tasks.mono_scene_fm.selfcorrect import beginning
from src.tasks.mono_scene_fm.selfcorrect.beginning import (
    as_text,
    beside,
    compare,
    contacts,
    judged,
    read_log,
)
from src.tasks.mono_scene_fm.selfcorrect.config import CONDITIONS, NAME, load
from src.tasks.mono_scene_fm.selfcorrect.gradients import Viewed
from src.tasks.mono_scene_fm.selfcorrect.network import SceneNetwork
from src.tasks.mono_scene_fm.selfcorrect.schedule import of_update
from src.tasks.mono_scene_fm.selfcorrect.start import Fresh, at_start
from src.tasks.mono_scene_fm.selfcorrect.updater import Updater
from src.utils.io import load_json, save_json
from tests.support.tasks.mono_scene_fm.rally import EveryClip
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    Renderer,
    Sticks,
    example,
    film,
    statistics_of,
    tiny,
)

E = "e036-e"
HEADS = dict(heatmap=0.5, tte=1.0, hitter=0.7)
SCRIPT = Path("src/tasks/mono_scene_fm/scripts/meiji/beginning.sh").resolve()


def row(step: int, base=2.0, norm=10.0, heads=1.0, added=None, hits=1) -> dict:
    """An update. ``heads`` are of what the untrained ones lose, and ``added`` of ``base``;
    without it, that of a run without contacts."""
    train = {"total": 99.0, "first/total": base}
    found = dict(
        step=step,
        name=f"view{step % 3}",
        flipped=step % 2 == 0,
        draws=[dict(s=step / 1e4, kind="alone")],
        grad_norm_before_clip=norm,
        train=train,
    )
    if added is not None:
        train |= {f"first/{k}": v * heads for k, v in HEADS.items()}
        train |= {"first/weighted_heatmap": base * added / 4}
        train |= {"first/weighted_floor": base * added * 3 / 4}
        train["first/total"] = base * (1 + added)
        found["targets"] = dict(
            heat_times=9.0, tte_times=9.0, hitters=0.0, hitter_sides=float(hits)
        )
    return found


UNTRAINED = {f"view{i}": HEADS for i in range(3)}


def test_the_first_update_loses_what_untrained_heads_and_e035_do():
    """The log of real updates: all its names, and all ratios are one."""
    e, stats, rows = example(frames=9), statistics_of(example()), {}
    for name in (NAME, E):
        cfg = tiny(name)
        torch.manual_seed(cfg.seed)
        rng = torch.Generator().manual_seed(cfg.seed)
        parts = SceneNetwork(cfg), Sticks(), stats, rng, Renderer()
        updater = Updater(*parts, EveryClip() if name == E else None)
        rows[name] = [json.loads(json.dumps(updater.step(e, lambda: film(9))))]
    cfg, known = tiny(E), EveryClip().of(e)
    rng = torch.Generator().manual_seed(cfg.seed)
    draws = [d._replace(kind="alone") for d in of_update(cfg, 0)]
    terms = at_start(Fresh(cfg), Sticks(), stats, Viewed(e, known), draws, rng)["terms"]
    found = contacts(rows[E], {e.name: terms})
    assert [found[k] for k in HEADS] == pytest.approx([1, 1, 1])
    assert beside(rows[E], rows[NAME])["base"] == pytest.approx(1)
    train = rows[E][0]["train"]
    more = train["first/total"] - rows[NAME][0]["train"]["first/total"]
    assert found["added"] == pytest.approx(
        more / rows[NAME][0]["train"]["first/total"], rel=1e-3
    )


def test_the_medians_are_those_of_the_last_hundred_updates():
    first = [row(i) for i in range(1, 3001)]
    run = [row(i, 9.0, 90.0, 9.0, 9.0) for i in range(1, 901)]
    # A fifth of them is far off, and every other one has no hit.
    late = [
        row(i, 2.1, 12.0, 0.6, 0.05, hits=i % 2) if i % 5 else row(i, 50, 500, 9.0, 3.0)
        for i in range(901, 1001)
    ]
    for r in late:
        if not r["targets"]["hitter_sides"]:
            r["train"]["first/hitter"] = 0.0
    other = [row(i, 1.9, 9.0) for i in range(1, 1200)]
    (found,) = compare(run + late, first, {"e036-b": other}, UNTRAINED)
    assert found["update"] == 1000
    values = {k: v["value"] for k, v in found["values"].items()}
    assert values == pytest.approx(
        dict(heatmap=0.6, tte=0.6, hitter=0.6, added=0.05, base=1.05, norm=1.2)
    )
    assert {v["state"] for v in found["values"].values()} == {"expected"}
    assert found["others"] == {"e036-b": pytest.approx(dict(base=0.95, norm=0.9))}
    text = as_text(E, 1000, [found])
    assert (
        "No condition to stop is met" in text and "Not there yet: update 3000" in text
    )


@pytest.mark.parametrize(
    "look,values,stops",
    [
        (1000, dict(tte=1.49), ""),
        (1000, dict(tte=1.5), "tte"),
        (3000, dict(tte=0.99), ""),
        (3000, dict(tte=1.0, hitter=1.2), "tte hitter"),
        (1000, dict(added=0.99), ""),
        (1000, dict(added=1.0), "added"),
        (3000, dict(added=1.0), "added"),
        (1000, dict(base=2.0), ""),
        (3000, dict(base=1.49), ""),
        (3000, dict(base=1.5), "base"),
        # A norm alone never does.
        (1000, dict(norm=50.0), ""),
        (3000, dict(norm=50.0, base=1.4), ""),
        (1000, dict(norm=4.0, base=1.5), "base norm"),
        (1000, dict(norm=3.9, base=1.5), ""),
    ],
)
def test_a_run_is_to_be_stopped_from_these_values_on(look, values, stops):
    usual = dict(heatmap=0.5, tte=0.5, hitter=0.5, added=0.1, base=1.0, norm=1.0)
    found = judged(usual | values, look)
    assert [k for k, v in found.items() if v["state"] == "STOP"] == stops.split()
    for name in values.keys() - set(stops.split()):
        assert found[name]["state"] == "recorded"
    text = as_text(E, look, [dict(update=look, values=found, others={})])
    assert ("A CONDITION TO STOP IS MET: " in text) == bool(stops)


def test_only_the_same_updates_are_compared():
    first, run = ([row(i) for i in range(1, 1001)] for _ in range(2))
    (found,) = compare(run, first, {}, None)
    assert found["values"].keys() == {"base", "norm"}  # as for A
    run[500] |= dict(flipped=not run[500]["flipped"])
    with pytest.raises(ValueError, match="Update 501: another view"):
        compare(run, first, {}, None)
    with pytest.raises(ValueError, match="e035-selfcorrect ends before update 1000"):
        compare(first, first[:999], {}, None)
    assert compare(first[:999], first, {}, None) == []


def write(path: Path, rows: list[dict], end: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + end)
    return path


def test_a_log_is_read_while_it_is_written(tmp_path):
    rows = [row(i) for i in range(1, 4)]
    assert read_log(write(tmp_path / "log", rows, '{"step": 4, "na')) == rows
    with pytest.raises(ValueError, match="not every update from the first one"):
        read_log(write(tmp_path / "resumed", rows[1:]))


def test_one_command_reads_the_logs_of_the_server(tmp_path):
    """Those of a run by itself, and those of two conditions in one job."""
    server, ids = tmp_path / "server", ["20261228T224446Z-457" + x for x in "89a"]
    settings = load(CONDITIONS[E]).events
    assert settings is not None
    start = save_json(
        dict(
            events_sha256=settings.table_sha256,
            rows=[dict(name=k, terms=v) for k, v in UNTRAINED.items()],
        ),
        tmp_path / "start.json",
    )
    log = "logs/version_0/metrics.jsonl"
    runs = [server / "main-4891/runs" / x / "result-files" for x in ids]
    write(runs[0] / log, [row(i) for i in range(1, 3100)])
    pair = runs[1]
    write(pair / E / log, [row(i, heads=1.6, added=0.1) for i in range(1, 1100)])
    write(pair / "e036-a" / log, [row(i, 2.1) for i in range(1, 1100)])
    # It gets the script and its arguments as the server would.
    fake = tmp_path / "bin/ssh"
    fake.parent.mkdir()
    fake.write_text('#!/bin/bash\nwhile [[ $1 != bash ]]; do shift; done\nexec "$@"\n')
    fake.chmod(0o755)
    env = os.environ | dict(
        PATH=f"{fake.parent}:{os.environ['PATH']}",
        RUNS_OF=str(server),
        CUDA_VISIBLE_DEVICES="",
    )

    def call(*line: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(SCRIPT), *line], env=env, capture_output=True, text=True
        )

    out = tmp_path / "out"
    done = call(str(out), str(start), ids[0], f"{E}={ids[1]}", f"e036-a={ids[1]}")
    assert done.returncode == 0, done.stderr
    assert "TO STOP IS MET: heatmap, tte, hitter" in done.stdout
    assert "e036-a beside e035-selfcorrect: base 1.05, norm 1" in done.stdout
    assert load_json(out / "beginning.json")["updates"] == 1099
    done = call(str(out), "-", ids[0], f"e036-a={ids[1]}")
    assert done.returncode == 0 and "| heatmap |" not in done.stdout
    # A log that is not there, and the log of another condition.
    done = call(str(out), "-", ids[0], f"e036-b={ids[2]}")
    assert done.returncode != 0 and "0 logs" in done.stderr
    done = call(str(out), str(start), ids[0], f"e036-d={ids[0]}")
    assert done.returncode != 0 and "not the log of e036-d" in done.stderr
    assert call(str(out), "-", ids[0], "e036-a=x;id").returncode == 2


def test_the_untrained_losses_are_those_of_the_same_contacts(tmp_path, monkeypatch):
    log = write(tmp_path / "log", [row(1, added=0.1)])
    start = save_json(dict(events_sha256="other", rows=[]), tmp_path / "start.json")
    line = [f"{E}={log}", "--first", str(log)]
    monkeypatch.setattr("sys.argv", ["beginning", *line, "--start", str(start)])
    with pytest.raises(ValueError, match="other contacts than the settings"):
        beginning.main()
    monkeypatch.setattr("sys.argv", ["beginning", *line])
    with pytest.raises(SystemExit):
        beginning.main()
