"""CPU checks of the E004 driver. Run with DATA pointing at the repository's data directory."""

from __future__ import annotations

import ast
import itertools
import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch

import conditions as c

c.use_source()

from src.tasks.mono_scene_fm.evaluation import probe as archived  # noqa: E402
from src.tasks.mono_scene_fm.features import encoders, run, smoke  # noqa: E402
from src.tasks.mono_scene_fm.features.backbones import ENCODERS  # noqa: E402
from src.tasks.mono_scene_fm.features.inputs import VideoInputs  # noqa: E402
from src.tasks.mono_scene_fm.training.data import Dataset, Example  # noqa: E402
from src.tasks.mono_scene_fm.training.features import Stream  # noqa: E402

import extract  # noqa: E402
import read_test  # noqa: E402

DATA = Path(os.environ["DATA"])


@pytest.mark.parametrize("name", ["l-w64", "l-w32"])
def test_every_time_is_filled_once_from_the_specified_part_of_a_window(name) -> None:
    config = c.condition(name)
    size, hop = {"l-w64": (64, 32), "l-w32": (32, 16)}[name]
    small = config.spec.model_copy(update={"dim": 2, "grid": (1, 1)})
    config = type(config)(config.name, small, config.chunk)
    for frames in (*range(1, 200), 423, 1056):
        seen: list[tuple[int, int]] = []

        def encode(i: int, j: int, seen: list[tuple[int, int]] = seen) -> torch.Tensor:
            seen.append((i, j))
            times = torch.arange(i, j, 2)
            return torch.stack([times, torch.full_like(times, i)], -1).view(-1, 1, 1, 2).bfloat16()

        # BF16 holds integers up to 256 exactly, so long clips compare the window table alone.
        grid, report = encoders.encode_video(config, frames, encode)
        even = frames - frames % 2
        filled = np.zeros(frames, int)
        for start, end, left, right in report["windows"]:
            filled[left:right] += 1
            if start < even:
                assert start % hop == 0 and end == min(start + size, even)
                assert left == (start + size // 4 if start else 0)
                assert right == (even if end == even else end - size // 4)
                if start and end < even:
                    assert right - left == hop
            else:
                assert (start, end, left, right) == (even, frames, even, frames)
        assert (filled == 1).all() and seen == [(s, e) for s, e, _, _ in report["windows"]]
        assert report["singleton_frame"] == (frames - 1 if frames % 2 else None)
        if frames <= 200:
            assert grid[:, 0, 0, 0].tolist() == list(range(0, frames, 2))


def test_vitl_is_built_with_the_arguments_of_the_archived_vitg() -> None:
    def arguments(path: Path, function: str, call: str) -> dict[str, str]:
        tree = ast.parse(path.read_text())
        body = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function)
        node = next(
            n for n in ast.walk(body)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == call
        )
        assert not node.args
        return {k.arg: ast.unparse(k.value) for k in node.keywords}

    archived_call = arguments(Path(encoders.__file__), "_vjepa", "vit_gigantic_xformers")
    assert arguments(Path(c.__file__), "load_vitl", "vit_large") == archived_call


def test_conditions_differ_from_the_control_only_in_model_and_window() -> None:
    control, *others = (c.condition(n).layout() for n in read_test.CONDITIONS)
    changed = [{k for k in control if control[k] != o[k]} for o in others]
    assert changed == [{"version", "model", "dim"}, {"version", "model", "dim", "chunk"}]


def test_features_of_another_condition_are_rejected() -> None:
    shas = {"g-w64": ENCODERS["vjepa"][1], "l-w64": c.CHECKPOINT_SHA, "l-w32": c.CHECKPOINT_SHA}
    identities = {
        n: dict(c.condition(n).layout(), model_files_sha256=s, input_width=768, normalization="ImageNet RGB")
        for n, s in shas.items()
    }
    for name, other in itertools.product(shas, shas):
        # Even if somebody renames the version.
        identity = dict(identities[other], version=identities[name]["version"])
        if name == other:
            c.check_identity(name, identity)
        else:
            with pytest.raises(ValueError, match="not its features"):
                c.check_identity(name, identity)
    with pytest.raises(ValueError, match="model_files_sha256"):
        c.check_identity("l-w64", dict(identities["l-w64"], model_files_sha256=shas["g-w64"]))


def dataset(frames: int, train_clips: int = 2) -> Dataset:
    """Channel 0 marks the ball's cell in the first frame of each pair, channel 1 in the second."""
    rng = np.random.default_rng(0)
    spec = c.condition("l-w64").spec.model_copy(update={"dim": 4})
    centers = archived.pixels((28, 48))
    k = np.array([[768.0, 0, 383.5], [0, 768.0, 223.5], [0, 0, 1]])
    splits: dict[str, list[Example]] = {"train": [], "val": []}
    for split, n in (("train", train_clips), ("val", 1)):
        for clip, camera in itertools.product(range(n), range(4)):
            cells = rng.integers(1344, size=frames)
            xy = centers[cells]
            xyz = np.column_stack([(xy - k[:2, 2]) / 768, np.ones(frames)]).astype(np.float32)
            features = torch.from_numpy(rng.normal(scale=0.01, size=((frames + 1) // 2, 28 * 48, 4))).float()
            for t in range(frames):
                features[t // 2, cells[t], t % 2] += 1
            row = dict(clip=f"clip_{split}{clip}", camera=f"cam{camera}", split=split, frames=frames)
            teacher = dict(
                ball_3d=xyz, ball_weight=np.ones(frames, np.float32),
                player_position=np.repeat(xyz[:, None], 4, 1), player_smpl_valid=np.ones((frames, 4), bool),
            )
            table = dict(frame=np.arange(frames), K=k, R=np.eye(3), t=np.zeros(3))
            splits[split].append(Example(row, table, teacher, features.view(-1, 28, 48, 4).bfloat16()))
    return Dataset(splits["train"], splits["val"], {"probe": ["synthetic"]}, specs=(spec,))


@pytest.mark.parametrize("frames", [120, 121])
def test_second_frame_moves_the_teacher_by_one_and_keeps_the_features(frames) -> None:
    data = dataset(frames)
    moved = read_test.shifted(data)
    for before, after in zip(data.val, moved.val, strict=True):
        first, second = (archived.targets(e, archived.VAL_STEP)[1][:, 0] for e in (before, after))
        ball = archived.targets(before, 1)[1][:, 0]
        np.testing.assert_array_equal(first, ball[::12])
        np.testing.assert_array_equal(second, ball[1::12])
        rows = after.features[::6]
        assert len(rows) == len(second) and torch.equal(rows, before.features[::6][: len(rows)])
        # 121 frames: the last one is an image grid that the first-frame test reads at index 120.
        assert (len(before.features[::6]), len(rows)) == ((11, 10) if frames == 121 else (10, 10))


def test_each_frame_is_read_from_its_own_signal() -> None:
    data = dataset(240, train_clips=4)
    result: dict[str, list[float]] = {}
    readouts = {}
    for frame, samples in (("first", data), ("second", read_test.shifted(data))):
        readout = read_test.fit(samples, False)
        readouts[frame] = readout
        errors = read_test.point_errors(samples, readout)["ball"]["feature"]
        result[frame] = list(itertools.chain(*errors.values()))
        original = archived.fit(samples, torch.device("cpu"), average=False)["ball"]
        assert original["feature"] == archived.summarize(result[frame])
        assert original["train_hits"] == readout.train_hits[1]
    assert np.median(result["first"]) < 1e-3 and np.median(result["second"]) < 1e-3
    carried = read_test.point_errors(read_test.shifted(data), readouts["first"])["ball"]["feature"]
    # The first frame's coefficients still point at the first frame's ball.
    truth = [archived.targets(e, 1)[1][:, 0] for e in data.val]
    apart = np.concatenate([np.linalg.norm(b[1::12] - b[::12], axis=1) for b in truth])
    np.testing.assert_allclose(list(itertools.chain(*carried.values())), apart, atol=1e-3)


def test_intervals_resample_clips_and_pool_points() -> None:
    a = {"clip_0": (1, 10), "clip_1": (30, 100)}
    b = {"clip_0": (5, 10), "clip_1": (30, 100)}
    one, two = read_test.interval([a]), read_test.interval([a, b])
    assert one["value"] == pytest.approx(31 / 110)
    # Four ordered draws: 0.1, the pooled rate twice, 0.3.
    assert one["ci95"] == pytest.approx(np.quantile([0.1, 31 / 110, 31 / 110, 0.3], (0.025, 0.975)))
    assert two["value"] == pytest.approx(4 / 110)
    assert two["ci95"] == pytest.approx(np.quantile([0.4, 4 / 110, 4 / 110, 0], (0.025, 0.975)))
    assert two["clips"] == pytest.approx({"clip_0": 0.4, "clip_1": 0.0})
    with pytest.raises(ValueError, match="same clips"):
        read_test.interval([a, {"clip_0": (1, 10)}])
    assert read_test.tally({"clip_0-cam0": [31.0, 32.0], "clip_0-cam1": [32.1]}, 32) == {"clip_0": (2, 3)}


def test_the_agreed_rules_use_the_first_frame_ball_on_the_native_grid(monkeypatch, tmp_path) -> None:
    result = read_test.measure("synthetic", dataset(240, train_clips=4))
    names = list(result["first"]["native"]["errors"]["ball"]["feature"])
    assert result["first"]["native"]["summary"]["ball"]["feature"]["points"] == 80 == 20 * len(names)
    monkeypatch.setattr(c, "READ", tmp_path)
    monkeypatch.setattr(c, "POINTS_SHA", result["first"]["points_sha256"])
    shas = {"g-w64": ENCODERS["vjepa"][1], "l-w64": c.CHECKPOINT_SHA, "l-w32": c.CHECKPOINT_SHA}

    def write(name: str, misses: int, **changes) -> None:
        """Every ball is found in the synthetic data. Push the first ``misses`` points of one view out."""
        report = json.loads(json.dumps(result))
        report["first"]["native"]["errors"]["ball"]["feature"][names[0]][:misses] = [32.5] * misses
        report["first"].update(changes)
        identity = dict(
            c.condition(name).layout(), model_files_sha256=shas[name], input_width=768, normalization="ImageNet RGB"
        )
        (tmp_path / f"{name}.json").write_text(json.dumps(dict(identity=identity, result=report)))

    # 80 points: 4 more misses are exactly 5 points, 5 more are 6.25.
    write("g-w64", 1), write("l-w64", 5), write("l-w32", 10)
    comparison = read_test.compare()
    rates = comparison["grids"]["native"]["within_32px"]
    assert rates["rates"]["g-w64 first"]["value"] == 79 / 80 and rates["rates"]["g-w64 second"]["value"] == 1
    assert rates["differences"]["l-w64 - g-w64"]["value"] == pytest.approx(-0.05)
    assert rates["differences"]["l-w32 - l-w64"]["value"] == pytest.approx(-0.0625)
    assert rates["differences"]["l-w32: second - first"]["value"] == pytest.approx(0.125)
    assert comparison["rules"]["use_vitl"] and not comparison["rules"]["use_32_frames"]
    write("l-w32", 0, ball_times={})
    with pytest.raises(ValueError, match="ball_times differs"):
        read_test.compare()


def test_the_gpu_script_needs_the_queue_and_flash(monkeypatch) -> None:
    monkeypatch.delenv("TENNIS_RUN_ID", raising=False)
    with pytest.raises(RuntimeError, match="training queue"):
        extract.job_id()
    windows = [list(w) for w in encoders.windows(423, 32)]
    meta = dict(windows=windows, input={"frames": 423}, sdpa_calls={"FLASH_ATTENTION": 24 * len(windows)})
    extract.check_example(meta)
    for calls in ({"EFFICIENT_ATTENTION": 24 * len(windows)}, {"FLASH_ATTENTION": 24}, {}):
        with pytest.raises(RuntimeError, match="Expected"):
            extract.check_example(dict(meta, sdpa_calls=calls))
    for broken in (windows[1:], windows[:3] + windows[4:], windows[:-1]):
        with pytest.raises(ValueError, match="[Ww]indows"):
            extract.check_example(dict(meta, windows=broken))


class Stub(torch.nn.Module):
    """Tokens hold the mean brightness of their own patch pair, through 24 real SDPA calls."""

    calls = 0

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1), requires_grad=False)

    def to(self, *args, **kwargs) -> Stub:
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Stub.calls += 1
        q = torch.zeros(1, 1, 2, 8)
        for _ in range(24):
            torch.nn.functional.scaled_dot_product_attention(q, q, q)
        stride = 1 if x.shape[2] == 1 else 2
        pooled = torch.nn.functional.avg_pool3d(x.mean(1, keepdim=True), (stride, 16, 16))
        return pooled.reshape(1, -1, 1).expand(-1, -1, 1024)


def test_extraction_stores_a_version_that_the_read_test_accepts(monkeypatch, tmp_path) -> None:
    source = VideoInputs(DATA)
    rows = [r for r in source.rows if (r["clip"], r["camera"]) == ("clip_000", "cam0")]
    original = smoke.attention

    @contextmanager
    def flash(*args):
        with original(*args) as calls:
            yield calls
        calls["FLASH_ATTENTION"] = calls.pop("cpu")  # no CUDA here, only the count is under test

    for name, value in dict(
        device_count=lambda: 1, is_bf16_supported=lambda: True, synchronize=lambda: None,
        get_device_properties=lambda _: type("P", (), {"total_memory": 16 * 2**30}),
        set_per_process_memory_fraction=lambda _: None, reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0, get_device_name=lambda _: "stub",
    ).items():
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    monkeypatch.setattr(smoke, "attention", flash)
    monkeypatch.setattr(run, "select_rows", lambda *_: rows)
    monkeypatch.setattr("src.tasks.mono_scene_fm.features.backbones.select_rows", lambda *_: rows)
    monkeypatch.setattr(c, "use_source", lambda: None)  # done above
    monkeypatch.setattr(c, "load_vitl", lambda: Stub().eval())
    monkeypatch.setattr(c, "FEATURES", tmp_path / "features")
    monkeypatch.setattr(c, "OUTPUT", tmp_path)
    monkeypatch.setattr(extract, "compare_official", lambda *_: {})
    monkeypatch.setenv("LSB_JOBID", "")
    monkeypatch.setenv("TENNIS_RUN_ID", "job-1")
    for name, size in c.WINDOWS.items():
        config = c.condition(name)
        root = tmp_path / "features" / config.spec.version
        monkeypatch.setattr("sys.argv", ["extract.py", "--data", str(DATA), name])
        Stub.calls = 0
        extract.main()
        count = len(list(encoders.windows(rows[0]["frames"], size)))
        assert Stub.calls == count
        meta = json.loads((root / "clip_000-cam0/meta.json").read_bytes())
        table = source.read(rows[0])
        assert meta["frame"] == table["frame"].tolist() and meta["job"] == "training-queue/job-1"
        assert meta["identity"]["model_files_sha256"] == c.CHECKPOINT_SHA and meta["identity"]["chunk"] == size
        # The training loader accepts it under its own condition and nowhere else.
        stream = Stream(source, root, config.spec, True)
        grid = stream.verify(rows[0], table).open()
        rgb = encoders.normalize(torch.from_numpy(source.decode(rows[0], table)), 768).mean(1)
        pairs = torch.stack([rgb[2 * t : 2 * t + 2].mean(0) for t in range(len(grid))])
        expected = torch.nn.functional.avg_pool2d(pairs.unsqueeze(1), 16)[:, 0]
        torch.testing.assert_close(grid[..., 0].float(), expected, atol=0.02, rtol=0.02)
        with pytest.raises(ValueError, match="incompatible feature version"):
            Stream(source, root, c.condition("g-w64").spec, True)
        # A repeated job verifies the finished example without another forward.
        extract.main()
        assert Stub.calls == count
        # A different driver or environment must not continue the same version.
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "another GPU")
        with pytest.raises(ValueError, match="Incompatible feature version"):
            extract.main()
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "stub")
