"""Numerical contracts shared by E003 through E005."""

import hashlib
import json
import math
import random
from unittest.mock import Mock

import pytest
import torch

from src.tasks.mono_scene_fm.configuration.experiments import CONFIGS, experiments
from src.tasks.mono_scene_fm.configuration.flow import FlowConfig
from src.tasks.mono_scene_fm.models.process import Process, ddim_coefficients
from src.tasks.mono_scene_fm.models.state import Scene, noise
from src.tasks.mono_scene_fm.models.transformer import Velocity
from src.tasks.mono_scene_fm.training.objective import masked_mse, projected_huber
from src.tasks.mono_scene_fm.training.runner import optimizer_for


@pytest.mark.parametrize("flag", [False, True])
def test_nonvisual_recipe_omits_ball_visual(tmp_path, flag) -> None:
    doc = json.loads((CONFIGS / "experiments.json").read_bytes())
    doc["runs"]["e012c-fm"][3]["ball_visual"] = flag
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="ball_visual"):
        experiments(path)


def test_matrix_uses_fixed_recipes_and_seed_replicates() -> None:
    all_configs = experiments()
    assert len(all_configs) == 94
    configs = {
        k: v
        for k, v in all_configs.items()
        if k[:4]
        not in {"e020", *(f"e0{n}" for n in (22, 23, 24, 26, 27, 29, 30, 31, 33, 34))}
    }
    assert len(configs) == 65
    previous = {k: v.model_dump(mode="json") for k, v in configs.items()}
    assert hashlib.sha256(
        json.dumps(previous, sort_keys=True).encode()
    ).hexdigest() == (
        "41dc8a423fbec6ea63e3d387d04664d5df3c2f4f44fcad6ec16858a9f914c51c"
    )
    for name, option in (
        ("e020-vjepa-a1024", dict(ball_version="m001-ball-a1024dp-v1")),
        ("e022-vjepa-contact", dict(contact=True)),
        ("e023-vjepa-reread", dict(reread=True)),
        ("e026-vjepa-web", dict(web_version="web-fixed34-v1", updates=40_000)),
        ("e027-vjepa-ray", dict(ball_ray=True)),
        ("e024-vjepa-fk", dict(fk_weight=40.0)),
    ):
        new = all_configs[name]
        assert new.model_dump() == configs["e013-vjepa-fm"].model_dump() | option
        assert FlowConfig.model_validate_json(new.model_dump_json()) == new
    # E029 is the union of the single changes, on both training seeds of E013.
    singles = [
        all_configs[name].model_dump()
        for name in ("e013-vjepa-fm", "e024-vjepa-fk", "e027-vjepa-ray")
    ]
    combined = singles[0] | singles[1] | singles[2]
    web = combined | all_configs["e026-vjepa-web"].model_dump()
    for suffix, seed in (("", 42), ("-43", 43)):
        plain = all_configs[f"e029-vjepa-comb{suffix}"]
        mixed = all_configs[f"e029-vjepa-comb-web{suffix}"]
        assert plain.model_dump() == combined | dict(seed=seed)
        assert mixed.model_dump() == web | dict(seed=seed, floor_weight=0.38)
        assert plain.updates == 30_000 and mixed.updates == 40_000
        # E030 changes the ray point in both, and hides detections in the mixture.
        closest = dict(ball_ray_origin="closest")
        point = all_configs[f"e030-vjepa-point{suffix}"]
        general = all_configs[f"e030-vjepa-general{suffix}"]
        assert point.model_dump() == plain.model_dump() | closest
        assert general.model_dump() == mixed.model_dump() | closest | dict(
            detection_dropout=0.15
        )
        # E031 adds the recordings on top of the 30,000 updates of the match.
        for tag, mix, updates in (("a", (3, 1), 40_000), ("b", (2, 1), 45_000)):
            joint = all_configs[f"e031-vjepa-meiji-{tag}{suffix}"]
            assert joint.model_dump() == plain.model_dump() | dict(
                meiji_version="meiji3-fm-v1", meiji_mix=mix, updates=updates
            )
            assert updates * mix[0] / sum(mix) == plain.updates
    earlier = {
        k: v.model_dump(mode="json")
        for k, v in all_configs.items()
        if not k.startswith(("e030", "e031", "e033", "e034"))
    }
    # All 75 settings, recorded before the E030 fields existed.
    assert hashlib.sha256(json.dumps(earlier, sort_keys=True).encode()).hexdigest() == (
        "401619c6fe8ae934ec4aa56eed7f3db366e829523c922a9e21814afc5e1b5457"
    )
    original = {
        k: v.model_dump(mode="json")
        for k, v in configs.items()
        if not k.startswith(("e017", "e018", "e019"))
    }
    assert len(original) == 61
    # The expanded settings recorded before E017, including E016's explicit version.
    assert hashlib.sha256(
        json.dumps(original, sort_keys=True).encode()
    ).hexdigest() == (
        "cebdb7cec12848385c8d53f5d4e0e0443e4bf24a3a6f561779f6b44589eab420"
    )
    baseline = configs["e013-vjepa-fm"]
    for name, change in (
        ("e017-vjepa-x0", dict(fm_target="x0")),
        (
            "e017-vjepa-x0-temporal",
            dict(fm_target="x0", temporal_weight=configs["e007g"].temporal_weight),
        ),
        ("e018-vjepa-videodrop", dict(video_dropout=0.3)),
        ("e019-vjepa-half", dict(train_clips=configs["e019-vjepa-half"].train_clips)),
    ):
        assert configs[name] == baseline.model_copy(update=change)
    assert configs["e016-vjepa-fm-ai2d"] == baseline.model_copy(
        update={"ball_version": "m001-ball-ai2d-v1"}
    )
    assert all(
        "ball_version" not in c.model_dump()
        for n, c in configs.items()
        if not n.startswith("e016")
    )
    assert configs["e015-vjepa-fm-43"] == baseline.model_copy(update={"seed": 43})
    assert configs["e015-vjepa-diffusion"] == configs["e012b-diffusion"].model_copy(
        update={"features": baseline.features}
    )
    large = configs["e008-l-fm"]
    assert configs["e015-vjepa-fm-l"] == baseline.model_copy(
        update=dict(width=large.width, heads=large.heads, layers=large.layers)
    )
    for name, parent in (
        ("e014-fm", "e012b-fm"),
        ("e014-fm-43", "e013b-fm-43"),
        ("e014-diffusion", "e012b-diffusion"),
    ):
        assert configs[name] == configs[parent].model_copy(
            update={"ball_visual": False}
        )
    for letter in ("b", "c"):
        assert configs[f"e013{letter}-fm-43"] == configs[f"e012{letter}-fm"].model_copy(
            update={"seed": 43}
        )
    for name, donor in (
        ("e013-4b-fm", "e004-4b-fm"),
        ("e013-vjepa-fm", "e011-vjepa-fm"),
    ):
        assert configs[name] == configs["e012b-fm"].model_copy(
            update={"features": configs[donor].features}
        )
    for run, parent, feedback_enabled in (
        ("e012a-fm", "e009k", False),
        ("e012b-fm", "e009k", True),
        ("e012b-diffusion", "e010b-diffusion", True),
        ("e012c-fm", "e010d-fm", True),
    ):
        assert configs[run] == configs[parent].model_copy(
            update=dict(ball_2d=True, ball_feedback=feedback_enabled)
        )
    for cfg_name, cfg in configs.items():
        if not cfg_name.startswith("e014"):
            assert cfg.ball_visual
            assert (
                FlowConfig.model_validate(cfg.model_dump(exclude={"ball_visual"}))
                == cfg
            )
        if not cfg_name.startswith(
            ("e012", "e013", "e014", "e015", "e016", "e017", "e018", "e019")
        ):
            assert not cfg.ball_2d and not cfg.ball_feedback
            assert cfg == FlowConfig.model_validate(
                cfg.model_dump(exclude={"ball_2d", "ball_feedback"})
            )
    for base, options in (
        ("e003c", dict(ball_2d=True)),
        ("e009k", dict(ball_feedback=True)),
        ("e012b-fm", dict(feedback_limit=None)),
        ("e012b-fm", dict(feedback_limit=5.0)),
        ("e012c-fm", dict(ball_visual=False)),
    ):
        with pytest.raises(ValueError, match="Ball"):
            FlowConfig.model_validate(configs[base].model_dump() | options)
    for method, base in (("fm", "e009k"), ("diffusion", "e010b-diffusion")):
        vjepa = configs[f"e005-vjepa-{method}"].features
        assert configs[f"e011-vjepa-{method}"] == configs[base].model_copy(
            update={"features": vjepa}
        )
    assert configs["e010d-fm"] == configs["e009k"].model_copy(
        update={"visual": False, "features": ()}
    )
    assert configs["e010d-fm"] == configs["e009m-fm"].model_copy(
        update={"feedback_limit": 4.0}
    )
    assert configs["e010a-fm"] == configs["e009k"].model_copy(
        update={"noise_sigma_frames": 4.0}
    )
    assert configs["e010b-diffusion"] == configs["e009l"].model_copy(
        update={"temporal_weight": 0.5}
    )
    assert configs["e010c-fm"] == configs["e009k"].model_copy(update={"seed": 43})
    smooth = {"e007n-fm": "e003c", "e007o-diffusion": "e003d"}
    for name, base in smooth.items():
        assert configs[name] == configs[base].model_copy(
            update={"noise_sigma_frames": 4.0}
        )
    for base, observed, feedback in (
        ("e003c", "e009i", "e009k"),
        ("e003d", "e009j", "e009l"),
    ):
        assert configs[observed] == configs[base].model_copy(update={"skeleton": True})
        assert configs[feedback].feedback_limit is not None
        assert (
            configs[feedback].model_copy(update={"feedback_limit": None})
            == configs[observed]
        )
        assert configs["e009m-" + configs[base].method] == configs[observed].model_copy(
            update={"visual": False, "features": ()}
        )

    assert [configs["e003" + c].method for c in "abcdef"] == [
        "fm",
        "fm",
        "fm",
        "diffusion",
        "regression",
        "fm",
    ]
    for name, cfg in configs.items():
        sizes = {"s": (256, 4, 4), "l": (512, 8, 8), "xl": (768, 12, 12)}
        size = sizes[name.split("-")[1]] if name.startswith("e008") else (384, 6, 6)
        if name == "e015-vjepa-fm-l":
            size = sizes["l"]
        assert (cfg.width, cfg.heads, cfg.layers, cfg.steps) == (*size, 16)
        assert cfg.temporal_weight == (
            0.5
            if name
            in {
                "e007g",
                "e007h",
                "e010b-diffusion",
                "e011-vjepa-diffusion",
                "e012b-diffusion",
                "e014-diffusion",
                "e015-vjepa-diffusion",
                "e017-vjepa-x0-temporal",
            }
            else 0
        )
        assert cfg.noise_sigma_frames == (
            4 if name in smooth or name == "e010a-fm" else 0
        )
        assert not cfg.pack_2x2
        assert (cfg.updates, cfg.warmup_updates, cfg.schedule, cfg.learning_rate) == (
            30000,
            1000,
            "cosine",
            0.0002,
        )
        assert (
            cfg.dropout,
            cfg.static_weight,
            cfg.weight_decay,
            cfg.exclude_from_decay,
        ) == (0.1, 0.1, 0.05, True)
        assert cfg.ema_decay == 0.999 and cfg.seed == (
            43 if name.endswith("-43") or name == "e010c-fm" else 42
        )
        if not name.startswith("e003"):
            assert (cfg.tau, cfg.loss, cfg.projection_weight) == (
                "zero_mix",
                "split",
                0.5,
            )
        assert FlowConfig.model_validate_json(cfg.model_dump_json()) == cfg
    for seed in (42, 43):
        for method in ("fm", "diffusion"):
            assert sorted(
                c.feature_dims
                for key, c in configs.items()
                if key.startswith(("e003", "e004"))
                and c.seed == seed
                and c.method == method
                and c.projection_weight
            ) == [(2048,), (2560,), (5120,)]
    for method in ("fm", "diffusion"):
        for source in ("dinov3", "vjepa", "da3", "concat"):
            assert configs[f"e005-{source}-{method}"].method == method
        for label in ("s", "l", "xl"):
            assert configs[f"e008-{label}-{method}"].method == method
    assert configs["e007g"].method == "fm" and configs["e007h"].method == "diffusion"
    for field in ("method", "tau", "loss"):
        with pytest.raises(ValueError):
            FlowConfig.model_validate(
                dict(configs["e003c"].model_dump(), **{field: "unknown"})
            )


def test_settings_before_e033_serialize_to_the_same_bytes() -> None:
    saved = {
        k: v for k, v in experiments().items() if not k.startswith(("e033", "e034"))
    }
    for name in ("fm_d384_l6", "fm_smoke"):
        raw = (CONFIGS / f"{name}.json").read_bytes()
        saved[name] = FlowConfig.model_validate_json(raw)
    assert len(saved) == 85
    lines = "\n".join(f"{k} {v.model_dump_json()}" for k, v in saved.items())
    # Computed with 8c6249d93, before teacher_version and zero_logit_mix existed.
    assert hashlib.sha256(lines.encode()).hexdigest() == (
        "43bce61ac8f0c91f1b36da6293dd049d7e21ea2afc01f4ec271b7738d39cd123"
    )


OLD, NEW = "m001-common-old-v1", "m001-common-new-v1"


@pytest.mark.parametrize(
    ("run", "change"),
    [
        ("apair", dict(teacher_version=OLD)),
        ("b", dict(teacher_version=NEW)),
        ("m", dict(teacher_version=NEW, detection_dropout=0.15)),
        ("s", dict(teacher_version=NEW, tau="zero_logit_mix")),
        (
            "ms",
            dict(teacher_version=NEW, detection_dropout=0.15, tau="zero_logit_mix"),
        ),
    ],
)
def test_e033_runs_differ_from_e029_only_by_their_changes(run, change) -> None:
    configs = experiments()
    for suffix in ("", "-43"):
        base = configs[f"e029-vjepa-comb{suffix}"]
        cfg = configs[f"e033-{run}{suffix}"]
        assert cfg.model_dump() == base.model_dump() | change
        assert FlowConfig.model_validate_json(cfg.model_dump_json()) == cfg


@pytest.mark.parametrize(
    ("name", "recipe", "settings"),
    [
        ("e033-apair", "c", dict(teacher_version=NEW)),
        ("e033-b", "c", {}),
        ("e033-b", "g", dict(teacher_version=NEW)),
        ("e033-b", "c", dict(teacher_version=NEW, detection_dropout=0.15)),
        ("e033-b", "c", dict(teacher_version=NEW, updates=40000)),
        ("e033-b", "c", dict(teacher_version=NEW, web_version="web-fixed34-v1")),
        ("e033-b", "c", dict(teacher_version=NEW, fk_weight=20.0)),
        ("e033-b", "c", dict(teacher_version=NEW, ball_ray_origin="closest")),
        ("e033-b-43", "c", dict(teacher_version=NEW)),  # with seed 42
        ("e033-m", "c", dict(teacher_version=NEW)),
        ("e033-m", "c", dict(teacher_version=NEW, detection_dropout=0.3)),
        ("e033-ms", "c", dict(teacher_version=NEW, detection_dropout=0.15)),
        ("e033-other", "c", dict(teacher_version=NEW)),
        ("e029-other", "c", dict(teacher_version=NEW)),
        ("e029-other", "g", {}),
    ],
)
def test_other_teacher_and_recipe_combinations_are_refused(
    tmp_path, name, recipe, settings
) -> None:
    doc = json.loads((CONFIGS / "experiments.json").read_bytes())
    base = doc["runs"]["e029-vjepa-comb"]
    doc["runs"] = {
        "e029-vjepa-comb": base,
        name: [recipe, base[1], 42, base[3] | settings],
    }
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        experiments(path)


@pytest.mark.parametrize("name", ["e003c", "e003d", "e003e"])
def test_endpoints_exact_reconstruction_and_oracle_sampler(name) -> None:
    process = Process(experiments()[name])
    eps = noise(2, torch.Generator().manual_seed(1))
    x = noise(2, torch.Generator().manual_seed(2))
    for value in (0.0, 0.25, 1.0):
        s = torch.tensor(value)
        state, target = process.training_pair(x, eps, s)
        if name == "e003c":
            torch.testing.assert_close(
                state.ball, (1 - value) * eps.ball + value * x.ball
            )
            torch.testing.assert_close(target.ball, x.ball - eps.ball)
        elif name == "e003d":
            torch.testing.assert_close(
                state.ball,
                math.sin(math.pi * value / 2) * x.ball
                + math.cos(math.pi * value / 2) * eps.ball,
            )
            torch.testing.assert_close(target, x)
        else:
            assert all(torch.count_nonzero(z) == 0 for z in state)
        torch.testing.assert_close(process.estimate(state, target, s), x)
    calls = []

    def oracle(state, s):
        calls.append(s.item())
        if name == "e003c":
            return Scene(*((b - a) / (1 - s) for a, b in zip(state, x, strict=True)))
        if name == "e003e":
            assert all(torch.count_nonzero(z) == 0 for z in state)
        return x

    sample = process.sample(2, torch.Generator().manual_seed(37), oracle)
    torch.testing.assert_close(sample, x)
    assert calls == ([0.0] if name == "e003e" else [i / 16 for i in range(16)])


def test_ddim_retains_each_noise_component() -> None:
    for k in range(16):
        a, b = ddim_coefficients(k, 16)
        assert a * math.cos(k * math.pi / 32) == pytest.approx(
            math.cos((k + 1) * math.pi / 32)
        )
        assert a * math.sin(k * math.pi / 32) + b == pytest.approx(
            math.sin((k + 1) * math.pi / 32)
        )
    assert ddim_coefficients(15, 16) == (0.0, 1.0)


def test_zero_mixture() -> None:
    t = Process(experiments()["e003c"]).time(
        torch.Generator().manual_seed(42), (100000,)
    )
    positive = t[t > 0]
    assert len(positive) / len(t) == pytest.approx(0.75, abs=0.005)
    assert float(positive.mean()) == pytest.approx(0.5, abs=0.005)
    assert positive.max() < 1 and t.min() == 0


def test_zero_logit_mix_exchanges_half_of_the_positive_times() -> None:
    configs = experiments()
    mixed, zero_mix = Process(configs["e033-s"]), Process(configs["e033-b"])
    count = 100_000
    rng, reference = (torch.Generator().manual_seed(42) for _ in range(2))
    streams = [random.Random(f"fm-time:42:{i}") for i in range(count)]
    s = torch.stack([mixed.time(rng, exchange=stream) for stream in streams])
    old = zero_mix.time(reference, (count,))
    assert s.dtype == torch.float32
    assert torch.equal(rng.get_state(), reference.get_state())

    def share(low: float, high: float) -> float:
        return float(((s >= low) & (s <= high)).float().mean())

    # A point mass, and one half each of U(0,1) and sigmoid(N(0,1)) for the rest.
    assert share(0, 0) == pytest.approx(0.25, abs=0.005)
    assert share(0.25, 0.75) == pytest.approx(0.4605, abs=0.005)
    assert share(15 / 16, 1) == pytest.approx(0.0247, abs=0.005)
    # The first uniform of each stream decides. All other times keep every bit.
    draws = [random.Random(f"fm-time:42:{i}") for i in range(count)]
    exchanged = torch.tensor([stream.random() < 0.5 for stream in draws])
    assert torch.equal(s[~exchanged], old[~exchanged])
    assert torch.equal(s == 0, old == 0)
    new = s[exchanged & (old > 0)].double().logit()
    assert float(new.mean()) == pytest.approx(0, abs=0.02)
    assert float(new.std()) == pytest.approx(1, abs=0.02)
    # Streams of neighbouring updates, and a stream and u, are not related.
    pairs = torch.stack((new[:-1], new[1:], old[exchanged & (old > 0)][1:].double()))
    assert (torch.corrcoef(pairs) - torch.eye(3)).abs().max() < 0.02


def test_time_stream_is_required_reproducible_and_of_fixed_length() -> None:
    configs = experiments()
    path, zero_mix = Process(configs["e033-ms"]), Process(configs["e033-m"])

    def rng(seed: int) -> torch.Generator:
        return torch.Generator().manual_seed(seed)

    old = {seed: float(zero_mix.time(rng(seed))) for seed in range(20)}
    assert 0 < sum(value == 0 for value in old.values()) < 20
    for seed, value in old.items():
        # The stream ends in the same state, whatever u and the coin were.
        a, b, c = (random.Random("fm-time:42:7") for _ in range(3))
        s = path.time(rng(seed), exchange=a)
        assert torch.equal(s, path.time(rng(seed), exchange=b))
        c.random(), c.random(), c.random()
        assert a.getstate()[1] == c.getstate()[1]
        # The losses of val use the times of every other condition.
        assert float(path.time(rng(seed), monitor=True)) == value
        assert float(zero_mix.time(rng(seed), monitor=True)) == value
    positive = next(seed for seed, value in old.items() if value > 0)
    for z, end in ((-40.0, 2**-24), (40.0, 1 - 2**-24)):
        fixed = Mock(random=lambda: 0.0, gauss=lambda mean, sd, z=z: z)
        s = path.time(rng(positive), exchange=fixed)
        assert s.dtype == torch.float32 and s.item() == end
    stream = random.Random(0)
    for process, arguments in (
        (path, {}),
        (path, dict(exchange=stream, monitor=True)),
        (path, dict(exchange=stream, shape=(2,))),
        (zero_mix, dict(exchange=stream)),
    ):
        with pytest.raises(ValueError, match="stream"):
            process.time(rng(0), **arguments)


def test_split_loss_has_one_vote_per_component() -> None:
    y = noise(2, torch.Generator())
    y.ball.fill_(1.0)
    y.players[..., :3] = 2
    y.players[..., 3:9] = 3
    y.players[..., 9:] = 4
    y.static.fill_(5.0)
    y.players[:, 1] = 100
    y.static[1] = 100
    w = Scene(
        torch.ones(2), torch.tensor([[1, 0, 1, 1]] * 2), torch.tensor([1, 0, 1, 1])
    )
    actual = masked_mse(
        y,
        Scene(*(torch.zeros_like(a) for a in y)),
        w,
        pelvis=w.players,
        loss="split",
        static_weight=0.1,
    )
    assert {k: v.item() for k, v in actual.items()} == dict(
        ball=1, pelvis=4, root=9, body=16, static=2.5, total=32.5
    )


def test_projection_mask_camera_and_depth_boundary() -> None:
    K = torch.diag(torch.tensor([32.0, 32.0, 1.0]))
    R = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t = torch.tensor([0.0, 0.0, 0.1])
    truth = torch.zeros(5, 3)
    pred = torch.tensor(
        [
            [0.05, -0.2, 0.0],
            [0.0, 0.0, -0.1],
            [10.0, 20.0, -2.0],
            [40.0, 10.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        requires_grad=True,
    )
    weight = torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0])
    value, excluded = projected_huber(pred, truth, weight, K, R, t)
    # One kept point has residuals 2 and .5, the other has two zeros.
    assert value.item() == pytest.approx((1.5 + 0.125) / 4)
    assert excluded.item() == 0.5
    value.backward()
    assert pred.grad.isfinite().all() and pred.grad[0].abs().sum() > 0
    assert pred.grad[1:].count_nonzero() == 0
    assert (
        projected_huber(pred, truth, torch.zeros_like(weight), K, R, t)[0].item() == 0
    )


def test_dropout_only_in_training_and_adamw_exclusions() -> None:
    cfg = experiments()["e003c"].model_copy(update=dict(width=16, heads=2, layers=1))
    model = Velocity(cfg)
    cond = model.condition(torch.zeros(1, 14, 24, 2048), 2)
    inputs = (noise(2, torch.Generator()), torch.tensor(0.2), cond)
    assert not torch.equal(model(*inputs).players, model(*inputs).players)
    model.eval()
    torch.testing.assert_close(model(*inputs), model(*inputs), atol=0, rtol=0)
    decay = {
        id(p): g["weight_decay"]
        for g in optimizer_for(model).param_groups
        for p in g["params"]
    }
    for key, p in model.named_parameters():
        exempt = key == "object_id" or key.startswith("norm.") or key.endswith(".bias")
        assert decay[id(p)] == (0 if exempt else 0.05)


@pytest.mark.parametrize("name", ["e004-27b-fm", "e004-4b-fm", "e003c"])
def test_full_width_feature_projection_and_shape_rejection(name) -> None:
    cfg = experiments()[name].model_copy(update=dict(width=16, heads=2, layers=1))
    model = Velocity(cfg)
    grids = tuple(torch.randn(1, 14, 24, d) for d in cfg.feature_dims)
    expected = model.visual(torch.cat(grids, -1).flatten(1, 2)) + model.grid
    torch.testing.assert_close(model.condition(grids, 2).visual, expected)
    with pytest.raises(ValueError, match="grids"):
        model.condition((*grids[:-1], grids[-1][:, :, :23]), 2)


@pytest.mark.parametrize("name", ["e003c", "e003d"])
def test_zero_sigma_preserves_original_draws_and_rng(name) -> None:
    cfg = experiments()[name]
    legacy = FlowConfig.model_validate(cfg.model_dump(exclude={"noise_sigma_frames"}))
    assert legacy == cfg
    reference = torch.Generator().manual_seed(73)
    actual = torch.Generator().manual_seed(73)
    for frames in (1, 17, 26):
        expected = Scene(
            *(
                torch.randn(shape, generator=reference)
                for shape in ((frames, 3), (frames, 4, 135), (4, 11))
            )
        )
        observed = Process(legacy).initial(frames, actual)
        torch.testing.assert_close(observed, expected, atol=0, rtol=0)
        assert torch.equal(actual.get_state(), reference.get_state())


def test_invalid_noise_settings_are_rejected() -> None:
    configs = experiments()
    for sigma in (-1.0, math.inf, math.nan, True):
        with pytest.raises(ValueError, match="noise_sigma_frames"):
            FlowConfig.model_validate(
                {**configs["e003c"].model_dump(), "noise_sigma_frames": sigma}
            )
    with pytest.raises(ValueError, match="noise_sigma_frames"):
        FlowConfig.model_validate(
            {**configs["e003e"].model_dump(), "noise_sigma_frames": 4.0}
        )


@pytest.mark.parametrize("frames,sigma", [(1, 4.0), (3, 4.0), (18, 1.25), (71, 4.0)])
def test_smooth_noise_only_mixes_time_within_each_player_coordinate(
    frames, sigma
) -> None:
    cfg = experiments()["e003c"].model_copy(update={"noise_sigma_frames": sigma})
    rng = torch.Generator().manual_seed(19)
    ref = torch.Generator().manual_seed(19)
    white = noise(frames, ref)
    actual = Process(cfg).initial(frames, rng)
    assert torch.equal(rng.get_state(), ref.get_state())
    assert torch.equal(white.ball, actual.ball)
    assert torch.equal(white.static, actual.static)
    assert actual.players.dtype == white.players.dtype
    for t in range(frames):
        weights = torch.tensor(
            [math.exp(-0.5 * ((t - i) / sigma) ** 2) for i in range(frames)],
            dtype=torch.float64,
        )
        expected = (weights[:, None, None] * white.players).sum(
            0
        ) / weights.square().sum().sqrt()
        torch.testing.assert_close(
            actual.players[t], expected.float(), atol=1e-6, rtol=1e-6
        )


def test_sigma_four_variance_at_every_frame_and_temporal_covariance(
    monkeypatch,
) -> None:
    from src.tasks.mono_scene_fm.models import process

    # Each input time has its own unit vector, exposing the exact linear filter.
    n = 81
    basis = noise(n, torch.Generator())
    basis.players.zero_()
    basis.players[:, 0, :n] = torch.eye(n)
    monkeypatch.setattr(process, "noise", lambda frames, rng: basis)
    eps = Process(experiments()["e007n-fm"]).initial(n, torch.Generator())
    kernel = eps.players[:, 0, :n].double()
    cov = kernel @ kernel.T
    torch.testing.assert_close(
        cov.diag(), torch.ones(n, dtype=torch.float64), atol=5e-7, rtol=0
    )
    for lag in (1, 4, 8, 16):
        assert cov[40, 40 + lag].item() == pytest.approx(
            math.exp(-(lag**2) / 64), abs=5e-7
        )
    assert (kernel[39] - 2 * kernel[40] + kernel[41]).norm().item() == pytest.approx(
        0.05343, abs=1e-5
    )


@pytest.mark.parametrize("name", ["e007n-fm", "e007o-diffusion"])
def test_training_and_autocast_sampling_share_initial_noise(name) -> None:
    path = Process(experiments()[name])
    initial = path.initial(1056, torch.Generator().manual_seed(0))
    calls: list[torch.Tensor] = []

    def predict(state, s):
        if not calls:
            torch.testing.assert_close(state, initial, atol=0, rtol=0)
        calls.append(s)
        return Scene(*(torch.zeros_like(x) for x in state))

    with torch.autocast("cpu", dtype=torch.bfloat16):
        path.sample(1056, torch.Generator().manual_seed(0), predict)
    assert len(calls) == 16


@pytest.mark.parametrize(
    ("name", "version"),
    [
        ("e013-vjepa-fm", "m001-ball-ai2d-v1"),
        ("e020-vjepa-a1024", None),
        ("e020-vjepa-a1024", "m001-ball-ai2d-v1"),
        ("e016-vjepa-fm-ai2d", None),
        ("e016-vjepa-fm-ai2d", "unknown"),
    ],
)
def test_ai_ball_input_is_exclusive_to_e016(tmp_path, name, version) -> None:
    doc = json.loads((CONFIGS / "experiments.json").read_bytes())
    doc["runs"][name][3]["ball_version"] = version
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="E016|ball_version"):
        experiments(path)


def test_clean_fm_conversions_velocity_weight_and_euler() -> None:
    configs = experiments()
    path = Process(configs["e017-vjepa-x0"])
    baseline = Process(configs["e013-vjepa-fm"])
    rng = torch.Generator().manual_seed(9)
    x, eps = noise(3, rng), noise(3, rng)
    for value in (0.0, 0.5, 15 / 16, 0.99, 1.0):
        s = torch.tensor(value)
        state, target = path.training_pair(x, eps, s)
        base_state, velocity = baseline.training_pair(x, eps, s)
        torch.testing.assert_close(state, base_state, atol=0, rtol=0)
        torch.testing.assert_close(target, x)
        torch.testing.assert_close(path.estimate(state, target, s), x)
        weight = path.mse_weight(s)
        assert weight is not None and weight.item() == pytest.approx(
            1 / max(1 - value, 0.05) ** 2
        )
        assert baseline.mse_weight(s) is None
        if value < 1:
            v = path.velocity(state, target, s)
            torch.testing.assert_close(v, velocity, rtol=0, atol=6e-5)
            torch.testing.assert_close(baseline.estimate(state, v, s), x)
    states = []

    def oracle(state, s):
        states.append(state)
        return x

    sample = path.sample(3, rng, oracle)
    assert len(states) == 16
    for step, state in enumerate(states):
        torch.testing.assert_close(
            state, path.training_pair(x, states[0], torch.tensor(step / 16))[0]
        )
    torch.testing.assert_close(sample, x)


def test_new_controls_reject_incompatible_paths() -> None:
    configs = experiments()
    for name, fields in (
        ("e003d", dict(fm_target="x0")),
        ("e003c", dict(fm_target="unknown")),
        ("e010d-fm", dict(video_dropout=0.3)),
        ("e003c", dict(video_dropout=1.0)),
        ("e003c", dict(web_version="web-fixed34-v1")),
        ("e019-vjepa-half", dict(train_clips=("clip_000",) * 22)),
        ("e029-vjepa-comb-web", dict(tau="zero_logit_mix")),
        ("e018-vjepa-videodrop", dict(tau="zero_logit_mix")),  # needed by ball_loss
        ("e017-vjepa-x0", dict(tau="zero_logit_mix")),
        ("e015-vjepa-diffusion", dict(tau="zero_logit_mix")),
    ):
        with pytest.raises(ValueError):
            FlowConfig.model_validate(configs[name].model_dump() | fields)
