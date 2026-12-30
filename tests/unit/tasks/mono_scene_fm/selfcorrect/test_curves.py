"""Ten weights on the same views: what they get, and what stops them."""

import json
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.nn.attention import sdpa_kernel

from src.tasks.mono_scene_fm.selfcorrect import curves
from src.tasks.mono_scene_fm.selfcorrect.curves import (
    CHECK,
    TIMES,
    VIEWS,
    Kept,
    Weights,
    as_logged,
    load_weights,
    measure,
    mixed,
    of_view,
    planned,
    taught,
)
from src.tasks.mono_scene_fm.selfcorrect.errors import errors, truth_of
from src.tasks.mono_scene_fm.selfcorrect.job import BACKENDS
from src.tasks.mono_scene_fm.selfcorrect.network import SceneNetwork, present
from src.tasks.mono_scene_fm.selfcorrect.objective import clip_of, losses, on_court
from src.tasks.mono_scene_fm.selfcorrect.run import Learner, Parts, monitor
from src.tasks.mono_scene_fm.selfcorrect.schedule import Draw
from src.tasks.mono_scene_fm.selfcorrect.score import GEOMETRY_ONLY, run_sampler
from src.tasks.mono_scene_fm.training.data import Dataset
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CPU,
    DOUBLES,
    SINGLES,
    Sticks,
    awake,
    example,
    statistics_of,
    tiny,
)

COMMIT = "c" * 40


def never(*_, **__):
    raise AssertionError("nothing is drawn, and no frames are read")


PARTS = Parts(Sticks(), never, never, never)


def view(i: int, split: str = "val", **row):
    slots = SINGLES if i % 3 == 1 else DOUBLES
    e = example(4 + i, slots, i, f"clip_{i:03}", split)
    more = dict(file=f"clip_{i:03}-cam0.npz", match="match_001", frames=4 + i)
    return replace(e, row=e.row | more | row)


def network(seed: int, cfg=None) -> SceneNetwork:
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        found = awake(SceneNetwork(cfg or tiny()), seed)
    return found.requires_grad_(False)


@pytest.fixture(scope="module")
def weights():
    return [Weights(n, network(n), network(n + 1)) for n in (10, 20, 30)]


STATS = statistics_of(view(0))


def test_the_losses_are_those_that_the_training_logged(weights):
    """Also when other weights saw every view before: the noise is that of one alone."""
    val = [view(4), view(1), view(2)]
    found = as_logged(weights, val, STATS, PARTS, CPU)
    data = Dataset([view(0)], val, {}, pinned=False, stats=STATS)
    for own, values in zip(weights, found, strict=True):
        learner = Learner(own.raw.cfg, data, CPU, PARTS)
        learner.updater.network.load_state_dict(own.raw.state_dict())
        # The CPU does not add in the same order every time.
        assert monitor([learner], val) == [pytest.approx(values, rel=1e-6)]
    assert found[0] != found[1]


def log_of(path, found, **changes):
    rows = [dict(step=1, train=0.5)]
    for updates, values in found.items():
        rows.append(dict(step=updates, val=values | changes))
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_a_view_gets_the_errors_of_its_generation_and_of_every_time(weights):
    e = view(3)
    found = of_view(e, weights, STATS, PARTS, CPU)
    assert found == json.loads(json.dumps(found, allow_nan=False))
    assert [*found] == ["10", "20", "30"]
    clip = clip_of(e, STATS, CPU)
    truth = truth_of(e, clip.slots, PARTS.fk, STATS.mean, CPU)
    rng = torch.Generator()
    for own in weights:
        row = found[str(own.updates)]
        sample, _ = run_sampler(GEOMETRY_ONLY, own.ema, clip, e.frames, None, PARTS)
        for name, scene in dict(first=sample.estimates[0], end=sample.scene).items():
            one = type(scene)(*(x[None] for x in scene))
            for key, value in errors(PARTS.fk, one, truth).items():
                assert row["generation"][name][key] == pytest.approx(value.item())
        for kind, net in dict(ema=own.ema, raw=own.raw).items():
            # Each time by itself, with the noise that it has among all of them.
            rng.manual_seed(curves.seed_of(e))
            plan = [Draw(s, "projected" if s else "alone", (), ()) for s in TIMES]
            whole = losses(
                net, PARTS.fk, e, STATS, plan, rng, never, None, regularized=False
            )
            assert len(row[kind]["first"]["loss"]["total"]) == 5
            assert len(row[kind]["second"]["loss"]["total"]) == 4
            for i in range(5):
                for key, value in whole.first[i].items():
                    assert row[kind]["first"]["loss"][key][i] == pytest.approx(
                        value.item()
                    )
            for place, i in enumerate((1, 2, 3, 4)):
                for key, value in whole.second[i].items():
                    assert row[kind]["second"]["loss"][key][place] == pytest.approx(
                        value.item()
                    )
            scenes = clip.stats.decode(whole.ends[1])
            for key, values in errors(PARTS.fk, scenes, truth).items():
                assert row[kind]["second"]["error"][key] == pytest.approx(
                    values.tolist()
                )


def test_perfect_velocities_have_no_error_at_any_time(weights, monkeypatch):
    """The noise and the path of the losses are those behind the errors in metres."""
    e = view(0)
    clip = clip_of(e, STATS, CPU)
    truth = truth_of(e, clip.slots, PARTS.fk, STATS.mean, CPU)
    real = curves.losses

    def perfect(*arguments, **options):
        found = real(*arguments, **options)
        target = STATS.normalize(e.target())
        ends = tuple(
            type(target)(
                *(x.expand(len(y), *x.shape) for x, y in zip(target, end, strict=True))
            )
            for end in found.ends
        )
        return found._replace(ends=ends)

    monkeypatch.setattr(curves, "losses", perfect)
    row = of_view(e, weights[:1], STATS, PARTS, CPU)["10"]["raw"]
    assert row["first"]["error"]["ball_m"] == pytest.approx([0] * 5, abs=1e-5)
    assert row["second"]["error"]["mpjpe_mm"] == pytest.approx([0] * 4, abs=1e-2)
    assert truth.pairs == [(0, 1), (2, 3)]
    assert on_court(e.target(), (0, 1, 2, 3)).ball.equal(truth.scene.ball)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_all_of_it_on_the_gpu(weights, tmp_path):
    """The noise, the weights and the errors are there, and the log is met again."""
    device = torch.device("cuda")
    there = [Weights(n, ema.to(device), raw.to(device)) for n, ema, raw in weights]
    parts, stats = replace(PARTS, fk=Sticks().to(device)), STATS.to(device)
    val = [view(4), view(1), view(2)]
    data = Dataset([view(0)], val, {}, pinned=False, stats=STATS)
    logged = {}
    with sdpa_kernel(BACKENDS):
        for own in there:
            learner = Learner(own.raw.cfg, data, device, parts)
            learner.updater.network.load_state_dict(own.raw.state_dict())
            (logged[own.updates],) = monitor([learner], val)
        log = log_of(tmp_path / "log", logged)
        order = [("match_001", e) for e in val] + [("taught", view(5))]
        measure(val, order, there, stats, parts, log, tmp_path, device)
        # The errors of the same scenes, here and on the CPU.
        e = view(3)
        clip = clip_of(e, STATS, CPU)
        found = []
        for where, fk in ((device, parts.fk), (CPU, PARTS.fk)):
            scenes = type(STATS.mean)(
                *(x.to(where) for x in on_court(e.target(), present(clip.slots)))
            )
            many = type(scenes)(*(torch.stack((x, 1.01 * x)) for x in scenes))
            truth = truth_of(e, clip.slots, fk, STATS.mean, where)
            found.append(errors(fk, many, truth))
    assert len(written(tmp_path)) == 4
    check = json.loads((tmp_path / CHECK).read_text())
    assert check["passed"] and check["share_of_the_limit"] < 0.01
    # The first of the two scenes is the teacher: what is left of its errors is rounding.
    least = dict(m=1e-6, mm=1e-3, px=1e-3)
    far = {
        key: (here, there)
        for key, there in ((k, v.tolist()) for k, v in found[1].items())
        if (here := found[0][key].tolist())
        != pytest.approx(there, rel=1e-4, abs=least[key.rsplit("_", 1)[1]])
    }
    assert found[0].keys() == found[1].keys() and not far


class Grid:
    """An example whose grid comes later, or never."""

    def __init__(self, whole, broken=False):
        self.whole, self.broken = whole, broken
        self.row, self.name, self.frames = whole.row, whole.name, whole.frames
        self.reads = 0

    def loaded(self):
        self.reads += 1
        if self.broken:
            raise ValueError(f"{self.name}: SHA-256 mismatch")
        return self.whole


def written(output):
    return [json.loads(line) for line in (output / VIEWS).read_text().splitlines()]


def test_what_was_measured_stays_when_a_later_view_fails(weights, tmp_path):
    val = [Grid(view(1)), Grid(view(2))]
    others = [Grid(view(3)), Grid(view(5), broken=True), Grid(view(6))]
    found = as_logged(weights, [e.whole for e in val], STATS, PARTS, CPU)
    log = log_of(
        tmp_path / "log", {w.updates: f for w, f in zip(weights, found, strict=True)}
    )
    order = [
        ("match_001", val[0]),
        ("taught", others[0]),
        ("match_001", val[1]),
        ("taught", others[1]),
        ("taught", others[2]),
    ]
    with pytest.raises(ValueError, match="clip_005-cam0: SHA-256"):
        measure(val, order, weights, STATS, PARTS, log, tmp_path, CPU)
    rows = written(tmp_path)
    names = ["clip_001-cam0.npz", "clip_003-cam0.npz", "clip_002-cam0.npz"]
    assert [r["view"] for r in rows] == names[: len(rows)] and len(rows) >= 1
    assert all(r["updates"].keys() == {"10", "20", "30"} for r in rows)
    check = json.loads((tmp_path / CHECK).read_text())
    assert check["passed"] and check["share_of_the_limit"] == 0
    assert [e.reads for e in val] == [1, 1]


def test_other_losses_than_those_of_the_log_stop_before_any_view(weights, tmp_path):
    val = [view(1), view(2)]
    found = as_logged(weights, val, STATS, PARTS, CPU)
    good = {w.updates: f for w, f in zip(weights, found, strict=True)}
    order = [("match_001", e) for e in val]

    def run(name, rows, **changes):
        (tmp_path / name).mkdir()
        log = log_of(tmp_path / name / "log", rows, **changes)
        return measure(val, order, weights, STATS, PARTS, log, tmp_path / name, CPU)

    ball = found[0]["first/ball"]
    near = {10: found[0] | {"first/ball": ball * 1.004}}
    assert run("near", good | near).keys() == {"check_seconds", "view_seconds"}
    assert len(written(tmp_path / "near")) == 2
    far = {10: found[0] | {"first/ball": ball * 1.006}}
    with pytest.raises(ValueError, match="not those of the log"):
        run("far", good | far)
    assert not (tmp_path / "far" / VIEWS).exists()
    check = json.loads((tmp_path / "far" / CHECK).read_text())
    assert not check["passed"] and check["updates"]["10"]["worst"] == "first/ball"
    with pytest.raises(ValueError, match="not those of the log"):
        run("exchanged", good | {10: found[1], 20: found[0]})
    with pytest.raises(FloatingPointError, match="after 20 updates is no number"):
        curves.against_the_log(
            {20: found[1] | {"total": float("nan")}},
            log_of(tmp_path / "log", good),
        )
    with pytest.raises(ValueError, match="other losses after 30"):
        run("absent", {10: found[0], 20: found[1]})


def test_only_the_parts_that_rounding_moves_may_be_further_from_the_log(
    weights, tmp_path
):
    (_, own, _) = as_logged(weights, [view(1), view(2)], STATS, PARTS, CPU)
    log = log_of(tmp_path / "log", {20: own})
    looser = {"second/ball", "first/projection_ball", "second/projection_ball"}
    assert looser | {"total", "first/total", "second/total"} <= own.keys()

    def check(name, factor):
        return curves.against_the_log({20: own | {name: own[name] * factor}}, log)

    parts = [k for k, v in own.items() if abs(v) * curves.LIMIT > curves.LEAST]
    assert looser < {*parts}
    for name in parts:
        assert check(name, 1.004)["passed"], name
        assert check(name, 1.006)["passed"] == (name in looser), name
        assert check(name, 0.98)["passed"] == (name in looser), name
        assert not check(name, 1.04)["passed"], name
    # All of it is written down: the values, what was allowed, and the worst share.
    found = check("second/ball", 1.02)
    row = found["updates"]["20"]
    assert found["limit"]["relative_of"].keys() == looser
    assert row["allowed"].keys() == row["found"].keys() == row["logged"].keys()
    assert row["allowed"]["second/ball"] == pytest.approx(0.03 * own["second/ball"])
    assert row["allowed"]["total"] == pytest.approx(0.005 * own["total"])
    assert row["worst"] == "second/ball"
    assert found["share_of_the_limit"] == pytest.approx(2 / 3)


IDENTITY = dict(version="v")


def saved(cfg, updates, **changes):
    own = network(updates, cfg).state_dict()
    values = dict(
        config=cfg.record(),
        commit=COMMIT,
        dataset=IDENTITY,
        torch=str(torch.__version__),
        device="cpu",
        step=updates,
        model=network(updates + 1, cfg).state_dict(),
        averages={"0.999": own},
        mean=tuple(STATS.mean),
        std=tuple(STATS.std),
    )
    return values | changes


def test_every_checkpoint_is_the_one_it_is_for(tmp_path):
    cfg = tiny()

    def load(second):
        files = []
        for updates, values in ((5, saved(cfg, 5, taken_from="whole")), (10, second)):
            path = tmp_path / f"step-{updates}.ckpt"
            torch.save(values, path)
            files.append((Kept(updates, "", "whole" if updates == 5 else None), path))
        return load_weights(files, COMMIT, cfg, IDENTITY, CPU)

    found, stats = load(saved(cfg, 10))
    assert [w.updates for w in found] == [5, 10]
    for own in found:
        for net, seed in ((own.ema, own.updates), (own.raw, own.updates + 1)):
            expected = network(seed, cfg).state_dict()
            assert all(v.equal(expected[k]) for k, v in net.state_dict().items())
            assert not any(p.requires_grad for p in net.parameters())
    assert stats.mean.ball.equal(STATS.mean.ball)
    moved = STATS.mean._replace(ball=STATS.mean.ball + 1)
    for changes, message in (
        (dict(step=15), "step-10.ckpt: {'step': 15}"),
        (dict(commit="d" * 40), "step-10.ckpt: {'commit'"),
        (dict(taken_from="whole"), "step-10.ckpt: {'taken_from'"),
        (dict(mean=tuple(moved)), "step-10.ckpt: other statistics"),
        (dict(dataset=dict(version="w")), "step-10.ckpt: another \\['dataset'\\]"),
        (dict(config=tiny(seed=1).record()), "step-10.ckpt: another \\['config'\\]"),
    ):
        with pytest.raises(ValueError, match=message):
            load(saved(cfg, 10, **changes))


def rows_of(match, clips, cameras, split="train"):
    return [
        dict(match=match, clip=f"{match}-{i:02}", camera=f"cam{c}", split=split)
        for i in range(clips)
        for c in range(cameras)
    ]


def test_the_taught_views_are_spread_over_the_clips_and_the_cameras():
    rows = [*rows_of("a", 23, 4), *rows_of("b", 3, 3)]
    found = taught(rows[::-1], dict(a=9, b=3))
    clips = [r["clip"] for r in found]
    assert clips[:9] == [f"a-{i:02}" for i in (0, 3, 6, 8, 11, 14, 16, 19, 22)]
    assert clips[9:] == [f"b-{i:02}" for i in range(3)]
    cameras = [int(r["camera"][-1]) for r in found]
    assert cameras == [0, 1, 2, 3, 0, 1, 2, 3, 0, 0, 1, 2]
    with pytest.raises(ValueError, match="b has 3 clips to train, not 4"):
        taught(rows, dict(b=4))


def test_any_first_part_of_the_order_is_fair():
    sets = {
        "match_001": rows_of("match_001", 11, 4),
        "match_006": rows_of("match_006", 37, 3),
        "taught": [*rows_of("match_002", 9, 1), *rows_of("match_004", 8, 1)],
    }
    order = mixed(sets)
    names = [(name, r["clip"], r["camera"]) for name, r in order]
    expected = [(k, r["clip"], r["camera"]) for k, v in sets.items() for r in v]
    assert sorted(names) == sorted(expected) and order == mixed(sets)
    for part in (0.25, 0.5, 0.75):
        first = order[: round(part * len(order))]
        counts = Counter(name for name, _ in first)
        for name, rows in sets.items():
            assert abs(counts[name] - part * len(rows)) <= 2
        cameras = Counter(r["camera"] for name, r in first if name == "match_006")
        assert max(cameras.values()) - min(cameras.values()) <= 2
    quarter = [r["clip"] for name, r in order[:43] if name == "match_001"]
    assert len(set(quarter)) == len(quarter) >= 10


def test_the_plan_names_every_five_thousand_updates():
    plan = planned()
    assert [w.updates for w in plan.weights] == [*range(5_000, 50_001, 5_000)]
    digests = {w.sha256 for w in plan.weights} | {plan.log_sha256}
    digests |= {w.taken_from for w in plan.weights if w.taken_from}
    assert len(digests) == 11 + 6 and all(len(d) == 64 for d in digests)
    whole = [w.updates for w in plan.weights if w.taken_from is None]
    assert whole == [20_000, 40_000, 45_000, 50_000]


def test_the_chosen_sets_leave_the_mirrored_views_out():
    train = [
        r for m, n in curves.TAUGHT["taught_others"].items() for r in rows_of(m, n, 3)
    ]
    train += rows_of("match_001", 44, 4)
    scored = dict(match_001=rows_of("match_001", 11, 4, "val"))
    data = SimpleNamespace(
        original_rows=lambda: (train, scored["match_001"]), scored_rows=lambda: scored
    )
    found = curves.chosen(data)
    assert {k: len(v) for k, v in found.items()} == dict(
        match_001=44, taught_001=44, taught_others=44
    )
    assert {r["match"] for r in found["taught_001"]} == {"match_001"}
    assert all(r["split"] == "train" for r in found["taught_others"])
