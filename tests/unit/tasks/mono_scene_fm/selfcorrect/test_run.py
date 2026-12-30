"""The supply of the updates, the run and its restart, on a few small views."""

import json
import time
from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from itertools import islice
from unittest.mock import Mock

import pytest
import torch

from src.tasks.mono_scene_fm.features.inputs import Row
from src.tasks.mono_scene_fm.selfcorrect import objective, run
from src.tasks.mono_scene_fm.selfcorrect.config import NAME
from src.tasks.mono_scene_fm.selfcorrect.data import FLIPPED
from src.tasks.mono_scene_fm.selfcorrect.objective import clip_of
from src.tasks.mono_scene_fm.selfcorrect.order import Step, steps
from src.tasks.mono_scene_fm.selfcorrect.run import (
    Condition,
    Parts,
    finished,
    train,
)
from src.tasks.mono_scene_fm.selfcorrect.sampler import sample
from src.tasks.mono_scene_fm.selfcorrect.supply import supply
from src.tasks.mono_scene_fm.selfcorrect.updater import Updater
from src.tasks.mono_scene_fm.training import saving
from src.tasks.mono_scene_fm.training.data import Dataset
from src.tasks.mono_scene_fm.training.recovery import Stopped, StoppingStore
from src.tasks.mono_scene_fm.training.saving import LAST, LOG, RECOVERY, Saver
from src.tasks.mono_scene_fm.training.snapshot import Watched, failures
from src.utils.artifact_store import LocalArtifactStore
from tests.support.tasks.mono_scene_fm.rally import EveryClip
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CPU,
    DOUBLES,
    SINGLES,
    Renderer,
    Sticks,
    example,
    statistics_of,
    tiny,
)

LENGTHS = 5, 8, 7
# When a checkpoint came to its end depends on the disk, too.
TIMES = ("seconds", "wait", "transfer", "checkpoint")


class Film:
    """Frames that name their view, and what was asked for."""

    def __init__(self, lengths=LENGTHS):
        self.lengths = lengths
        self.steps: list[Step] = []
        self.open = 0
        self.totals: dict[str, float] = {}

    def __call__(self, order: Iterator[Step]):
        self.open += 1
        try:
            for step in order:
                self.steps.append(step)
                value = 10 * step.view + step.mirrored
                shape = self.lengths[step.view], 4, 6, 3
                yield torch.full(shape, value, dtype=torch.uint8)
        finally:
            self.open -= 1


def dataset(lengths=LENGTHS, seed: int = 0) -> Dataset:
    def view(i: int, frames: int, mirrored: bool = False, split: str = "train"):
        slots = SINGLES if i == 1 else DOUBLES
        name = f"clip_{i:03}"
        e = example(frames, slots, seed + i + 50 * mirrored, name, split)
        row = dict(e.row, times=frames)
        if mirrored:
            row[FLIPPED] = True
        return replace(e, row=row, features=e.features.bfloat16())

    plain = [view(i, n) for i, n in enumerate(lengths)]
    mirrored = [view(i, n, True) for i, n in enumerate(lengths)]
    val = [view(9, 6, split="val"), view(8, 4, split="val")]
    train_views = [*plain, *mirrored]
    return Dataset(
        train_views, val, dict(version="v"), pinned=True, stats=statistics_of(plain[0])
    )


def parts(films=None) -> Parts:
    """``films`` gets the film that the run opens."""

    def opened(rows):
        film = Film([r["times"] for r in rows])
        if films is not None:
            films.append(film)
        return film

    return Parts(Sticks(), Renderer(), opened, lambda frames: pytest.fail("encoded"))


def small(condition=NAME, **changes):
    values = dict(
        updates=14, warmup_updates=2, checkpoint_every=5, validate_every=7, layers=2
    )
    return tiny(condition, **(values | dict(redraw_layers=(2,)) | changes))


def without_times(rows):
    return [
        {k: v for k, v in row.items() if not any(t in k for t in TIMES)} for row in rows
    ]


def log(root):
    text = (root / "logs/version_0/metrics.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines()]


def last(root):
    return torch.load(root / LAST, weights_only=True)


def equal(x, y) -> bool:
    if isinstance(x, torch.Tensor):
        return isinstance(y, torch.Tensor) and torch.equal(x, y)
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(equal(x[k], y[k]) for k in x)
    if isinstance(x, list | tuple):
        return len(x) == len(y) and all(map(equal, x, y))
    return bool(x == y)


def go(cfg, data, root, own=None, resume=None, store=LocalArtifactStore):
    condition = Condition(cfg, own or parts(), resume=resume)
    (result,) = train([condition], data, store(root), "commit", CPU)
    return result


def test_every_update_gets_its_view_and_only_a_drawing_gets_frames():
    cfg, data, film = small(), dataset(), Film()

    def order():
        return islice(steps(cfg, 3), 25)

    seen = []
    for item, step in zip(supply(data, order, film, CPU), order(), strict=True):
        assert item.step == step
        source = data.train[step.view + 3 * step.mirrored]
        assert item.example.row == source.row
        assert torch.equal(item.example.features, source.features)
        assert (item.frames is not None) == step.redrawn
        if item.frames is not None:
            assert item.frames.unique().tolist() == [10 * step.view + step.mirrored]
        seen.append(step)
    assert film.steps == [s for s in seen if s.redrawn] and film.open == 0
    assert 0 < len(film.steps) < len(seen)


def test_a_film_of_other_views_stops_the_run():
    cfg, data = small(), dataset()

    def order():
        return islice(steps(cfg, 3), 25)

    with pytest.raises(RuntimeError, match="another view arrived"):
        list(supply(data, order, Film((6, 6, 6)), CPU))

    class Short(Film):
        def __call__(self, order):
            yield from islice(super().__call__(order), 2)

    with pytest.raises(RuntimeError, match="StopIteration"):
        list(supply(data, order, Short(), CPU))


def test_a_restart_ends_bit_for_bit_like_a_run_without_a_stop(tmp_path):
    cfg, data = small(), dataset()
    films: list[Film] = []
    result = go(cfg, data, tmp_path / "a", parts(films))
    with pytest.raises(Stopped):
        go(cfg, data, tmp_path / "b", store=StoppingStore)
    # The run sees that it has been stopped at one of the next updates.
    before = log(tmp_path / "b")[:5]
    assert before[-1]["step"] == 5
    path = tmp_path / "b" / RECOVERY[1]
    # Whatever this process has drawn in the meantime is not part of the run.
    torch.rand(3)
    go(cfg, data, tmp_path / "c", parts(films), resume=path)

    whole, resumed = last(tmp_path / "a"), last(tmp_path / "c")
    assert whole.keys() == resumed.keys()
    assert [k for k in whole if not equal(whole[k], resumed[k])] == []
    rows = log(tmp_path / "a")
    assert without_times(rows) == without_times(before + log(tmp_path / "c"))
    assert [r["step"] for r in rows] == list(range(1, 15))
    assert [r["step"] for r in rows if "val" in r] == [7, 14]
    # The weights behind a drawing moved only in some updates, and the file says so.
    drawing = sum(s.redrawn for s in islice(steps(cfg, 3), 14))
    assert 0 < drawing < 14
    first, second = (film.steps for film in films)
    assert len(first) == drawing and second == [s for s in first if s.done >= 5]
    assert whole["updates_with_drawing"] == result["updates_with_drawing"] == drawing
    assert rows[-1]["updates_with_drawing"] == drawing


E, A = "e036-e", "e036-a"


def pair(resume=(), films=None, **changes):
    """E draws and learns the contacts, and A does neither."""
    of_e = replace(parts(films), events=EveryClip())
    of_a = replace(parts(films), redraw=lambda *_: pytest.fail("drawn"))
    found = zip((E, A), (of_e, of_a), resume or (None, None), strict=True)
    return [
        Condition(small(name, **changes), own, name, path) for name, own, path in found
    ]


def test_side_by_side_each_ends_bit_for_bit_as_it_does_alone(tmp_path, monkeypatch):
    """With dropout, with the contacts in one of them, and after a stop of both."""
    data = dataset()
    for c in pair():
        go(c.cfg, data, tmp_path / "alone" / c.place, c.parts)
    supplied = Mock(side_effect=supply)
    monkeypatch.setattr(run, "supply", supplied)
    films: list[Film] = []

    def together(root, store=LocalArtifactStore, resume=()):
        conditions = pair(resume, films)
        return train(conditions, data, store(tmp_path / root), "commit", CPU)

    results = together("both")
    # One read of a view for the two of them, and one of its frames, if E draws.
    drawing = [s for s in islice(steps(small(E), 3), 14) if s.redrawn]
    (film,) = films
    assert supplied.call_count == 1 and film.steps == drawing
    assert [r["updates_with_drawing"] for r in results] == [len(drawing), 0]
    assert [r["beside"] for r in results] == [[A], [E]]

    with pytest.raises(Stopped):
        together("stopped", StoppingStore)
    paths = [tmp_path / "stopped" / name / RECOVERY[1] for name in (E, A)]
    torch.rand(3)
    together("resumed", resume=paths)

    for name in (E, A):
        alone = tmp_path / "alone" / name
        whole, rows = last(alone), without_times(log(alone))
        assert whole["config"]["name"] == name and whole["step"] == 14
        for root in ("both", "resumed"):
            found = last(tmp_path / root / name)
            assert whole.keys() == found.keys()
            assert [k for k in whole if not equal(whole[k], found[k])] == []
        assert without_times(log(tmp_path / "both" / name)) == rows
        before = log(tmp_path / "stopped" / name)[:5]
        assert before[-1]["step"] == 5
        assert without_times(before + log(tmp_path / "resumed" / name)) == rows, (
            "the rows after the stop"
        )
        network, _, _ = finished(
            tmp_path / "both" / name / LAST, small(name), data.identity, CPU, 0.999
        )
        assert equal(dict(network.state_dict()), whole["averages"]["0.999"])


def test_they_go_on_together_or_not_at_all(tmp_path):
    data = dataset()
    stopped = {}
    for every in (5, 4):
        root = tmp_path / str(every)
        with pytest.raises(Stopped):
            train(
                pair(checkpoint_every=every), data, StoppingStore(root), "commit", CPU
            )
        stopped[every] = [root / name / RECOVERY[1] for name in (E, A)]
    assert {torch.load(p, weights_only=True)["step"] for p in stopped[4]} == {4}

    def refused(message, conditions):
        root = tmp_path / message
        with pytest.raises(ValueError, match=message):
            train(conditions, data, LocalArtifactStore(root), "commit", CPU)
        assert not list(root.rglob("metrics.jsonl"))

    of_e, of_a = stopped[5]
    refused("not at all: e036-e after 5, e036-a after 0", pair((of_e, None)))
    refused("not at all: e036-e after 0, e036-a after 5", pair((None, of_a)))
    # A checkpoint of the other one.
    refused("another .*config", pair((of_a, of_e)))
    # Different updates, as after files that somebody has mixed.
    saved = torch.load(of_a, weights_only=True)
    torch.save(saved | dict(step=6), tmp_path / "other.ckpt")
    refused("e036-e after 5, e036-a after 6", pair((of_e, tmp_path / "other.ckpt")))

    first, second = pair()
    refused("e036-e draws, so it comes before e036-a", [second, first])
    other = replace(second, cfg=small(A, learning_rate=1e-4))
    refused("e036-a beside e036-e: another .'learning_rate'", [first, other])


def test_long_views_take_less_memory_and_give_the_same_run(tmp_path, monkeypatch):
    """Bit for bit, with dropout and with everything that comes after them."""
    cfg, data = small(), dataset()
    kept: dict[str, list[tuple[int, int]]] = {}
    for name, limit in (("none", 99), ("some", 7), ("all", 0)):
        monkeypatch.setattr(objective, "RECOMPUTE_FROM", limit)
        sizes = kept.setdefault(name, [])

        class Counting(Updater):
            def step(self, example, *args, sizes=sizes, **kwargs):
                held = 0

                def pack(x):
                    nonlocal held
                    held += x.nbytes
                    return x

                with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
                    row = super().step(example, *args, **kwargs)
                sizes.append((example.frames, held))
                return row

        monkeypatch.setattr(run, "Updater", Counting)
        go(cfg, data, tmp_path / name)
    whole = last(tmp_path / "none")
    for name in ("some", "all"):
        found = last(tmp_path / name)
        assert [k for k in whole if not equal(whole[k], found[k])] == []
        assert without_times(log(tmp_path / name)) == without_times(
            log(tmp_path / "none")
        )
    for (frames, a), (_, b) in zip(kept["none"], kept["some"], strict=True):
        assert (b < a) == (frames >= 7)


def test_the_updates_do_not_wait_for_drive_and_stay_the_same(tmp_path):
    """Checkpoints after 5 and 10 of 14 updates. Drive takes the first one only after
    three more updates."""
    cfg, data = small(), dataset()
    go(cfg, data, tmp_path / "plain")
    seen: list[int] = []

    class Slow(LocalArtifactStore):
        def publish_file(self, path):
            super().publish_file(path)
            if path.name == RECOVERY[1].name:
                deadline = time.monotonic() + 60
                while len(log(root)) < 8 and time.monotonic() < deadline:
                    time.sleep(0.01)
                seen.append(len(log(root)))

    root = tmp_path / "slow"
    result = go(cfg, data, root, store=Slow)
    assert len(seen) == 1 and seen[0] >= 8
    assert equal(last(tmp_path / "plain"), last(root))
    rows, plain = log(root), log(tmp_path / "plain")
    told = {r["checkpoint"]["step"]: r["step"] for r in rows if "checkpoint" in r}
    assert told[5] >= 8 and told.keys() <= {5, 10}
    for row, other in zip(rows, plain, strict=True):
        names = ("step", "train", "grad_norm_before_clip", "draws", "val")
        assert [row.get(k) for k in names] == [other.get(k) for k in names]
    assert result["checkpoints_not_sent"] == []


def test_a_checkpoint_written_late_holds_the_update_that_it_names(
    tmp_path, monkeypatch
):
    """Those after 5 and 10 of 14 updates, three updates late, against those of a run
    whose updates wait until each file is there. All of it: the weights, the optimizers,
    the averages and the random numbers."""
    data, updates = dataset(), 14

    def checkpoints(root):
        train(pair(), data, LocalArtifactStore(root), "commit", CPU)
        files = {5: RECOVERY[1], 10: RECOVERY[0]}
        return {
            (name, step): torch.load(root / name / file, weights_only=True)
            for name in (E, A)
            for step, file in files.items()
        }

    save, write, ahead = Saver.save, torch.save, []

    def and_wait(self, states, *, last):
        save(self, states, last=last)
        if self._work is not None:
            self._work[0].join()

    with monkeypatch.context() as patch:
        patch.setattr(Saver, "save", and_wait)
        expected = checkpoints(tmp_path / "waiting")
    # Else a file with values of a later update could pass.
    for name in (E, A):
        five, ten = expected[name, 5], expected[name, 10]
        assert (five["step"], ten["step"]) == (5, 10)
        moving = {"model", "optimizer", "averages", "rng", "dropout_rng"}
        assert moving <= {k for k in five if not equal(five[k], ten[k])}

    def late(state, path):
        step, log_of_a = state["step"], tmp_path / "late" / A / LOG
        if step < updates:
            deadline = time.monotonic() + 60
            while (done := log_of_a.read_bytes().count(b"\n")) < step + 3:
                assert time.monotonic() < deadline, "the updates do not go on"
                time.sleep(0.01)
            ahead.append((step, done - step))
        write(state, path)

    monkeypatch.setattr(saving.torch, "save", late)
    found = checkpoints(tmp_path / "late")
    assert [step for step, _ in ahead] == [5, 5, 10, 10]
    assert all(more >= 3 for _, more in ahead)
    for key, state in expected.items():
        assert state.keys() == found[key].keys()
        assert [k for k in state if not equal(state[k], found[key][k])] == [], key


def test_the_check_of_the_checkpoints_changes_no_run(tmp_path):
    data = dataset()
    found: list[Row] = []
    watching = partial(Watched, found=found)

    def runs(root, **kwargs):
        store = LocalArtifactStore(tmp_path / root)
        return train(pair(), data, store, "commit", CPU, **kwargs)

    runs("plain")
    runs("watched", saving=watching)
    assert [row["update"] for row in found] == [5, 10] and failures(found, 2) == []
    for name in (E, A):
        plain, watched = (tmp_path / root / name for root in ("plain", "watched"))
        for file in (LAST, *RECOVERY):
            states = (torch.load(d / file, weights_only=True) for d in (plain, watched))
            assert equal(*states)
        assert without_times(log(plain)) == without_times(log(watched))


def test_only_the_same_run_goes_on(tmp_path):
    cfg, data = small(), dataset()
    with pytest.raises(Stopped):
        go(cfg, data, tmp_path / "a", store=StoppingStore)
    path = tmp_path / "a" / RECOVERY[1]

    def refused(name, message, cfg=cfg, data=data, resume=path, commit="commit"):
        with pytest.raises(ValueError, match=message):
            train(
                [Condition(cfg, parts(), resume=resume)],
                data,
                LocalArtifactStore(tmp_path / name),
                commit,
                CPU,
            )
        assert not (tmp_path / name / "logs/version_0/metrics.jsonl").exists()

    refused("b", "config", cfg=small(learning_rate=1e-4))
    refused("c", "dataset", data=replace(data, identity=dict(version="w")))
    refused("d", "another commit", commit="other")
    wrong = data.stats._replace(
        mean=data.stats.mean._replace(ball=data.stats.mean.ball + 1)
    )
    refused("e", "different statistics", data=replace(data, stats=wrong))
    refused("f", "the mirrored ones", data=replace(data, train=data.train[:5]))
    go(cfg, data, tmp_path / "g")
    refused("h", "already finished", resume=tmp_path / "g" / LAST)
    with pytest.raises(ValueError, match="not finished"):
        finished(path, cfg, data.identity, CPU, 0.999)
    # Unless just these updates are asked for.
    step = torch.load(path, weights_only=True)["step"]
    assert finished(path, cfg, data.identity, CPU, 0.999, step)[2]["step"] == step
    with pytest.raises(ValueError, match="not finished"):
        finished(tmp_path / "g" / LAST, cfg, data.identity, CPU, 0.999, step)


def test_an_update_out_of_its_turn_stops_the_run(monkeypatch, tmp_path):
    real = run.steps
    monkeypatch.setattr(run, "steps", lambda cfg, views, start: real(cfg, views, 1))
    with pytest.raises(RuntimeError, match="Update 1 got that of"):
        go(small(), dataset(), tmp_path / "a")


def test_the_scored_network_is_the_registered_average(tmp_path):
    cfg, data = small(), dataset()
    go(cfg, data, tmp_path)
    network, stats, saved = finished(
        tmp_path / LAST, cfg, data.identity, CPU, cfg.scored_ema
    )
    assert equal(dict(network.state_dict()), saved["averages"]["0.999"])
    assert not equal(saved["averages"]["0.999"], saved["averages"]["0.9999"])
    assert not equal(dict(network.state_dict()), saved["model"])
    assert equal(tuple(stats.mean), tuple(data.stats.mean))
    assert not any(p.requires_grad for p in network.parameters())


def test_fits_one_view_and_generates_it(tmp_path):
    """The whole of it learns: 300 updates of a view, and 16 steps from noise."""
    cfg = small(
        width=96,
        ffn_width=192,
        updates=300,
        warmup_updates=20,
        validate_every=300,
        checkpoint_every=300,
        learning_rate=5e-3,
        weight_decay=0.0,
        dropout=0.0,
        stochastic_depth=0.0,
        ema_decays=(0.9,),
        scored_ema=0.9,
    )
    data = dataset((6,))
    # Both have the same scene, so the network cannot mix two of them up.
    data = replace(
        data, train=[data.train[0], replace(data.train[0], row=data.train[1].row)]
    )
    go(cfg, data, tmp_path)
    rows = log(tmp_path)

    def mean(part, key):
        return sum(r["train"].get(key, 0.0) for r in part) / len(part)

    for key in ("first/total", "second/total"):
        found = [r for r in rows if key in r["train"]]
        assert mean(found[-30:], key) < 0.2 * mean(found[:10], key), key

    network, stats, _ = finished(tmp_path / LAST, cfg, data.identity, CPU, 0.9)
    view = data.train[0]
    got = sample(
        network,
        Sticks(),
        clip_of(view, stats, CPU),
        view.frames,
        0,
        16,
        (4, 8, 12),
        Renderer(),
        lambda: torch.zeros(6, 4, 6, 3, dtype=torch.uint8),
    ).scene
    truth = view.target()
    known = truth.ball[view.weights().ball > 0], got.ball[view.weights().ball > 0]
    spread = (known[0] - stats.mean.ball).norm(dim=-1).mean()
    assert (known[1] - known[0]).norm(dim=-1).mean() < 0.1 * spread
    pelvis = (got.players - truth.players)[..., :3].norm(dim=-1).mean()
    assert pelvis < 0.1
