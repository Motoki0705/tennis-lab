"""Saved features to weights to saved predictions, with small synthetic features on the CPU."""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from src.tasks.ball_detection.evaluation.top_point.cases import Case, load_cases
from src.tasks.ball_detection.evaluation.top_point.predictions import read_predictions
from src.tasks.ball_detection.scripts import evaluate, train
from src.tasks.ball_detection.vjepa import predict_cli, train_cli
from src.tasks.ball_detection.vjepa.decoder import load_decoder
from src.tasks.ball_detection.vjepa.features import (
    FeatureFile,
    FeaturePins,
    open_features,
    verify_split,
)
from src.tasks.ball_detection.vjepa.inference import predict_points
from src.tasks.ball_detection.vjepa.targets import pair_targets
from src.tasks.ball_detection.vjepa.training import TrainingConfig, train_decoder
from src.utils.io import save_json
from tests.support.tasks.ball_detection.top_point import SmallMatch, small_match
from tests.support.tasks.ball_detection.vjepa import case, readable_ball, write_features

pytestmark = pytest.mark.integration
CPU = torch.device("cpu")
FRAMES = 65  # odd: the last time step holds one frame


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    """These tensors are tiny; on a busy machine more threads only wait for each other."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@dataclass(frozen=True)
class Store:
    root: Path
    pins: FeaturePins
    train: tuple[Case, ...]
    val: Case
    receipt: Path

    def open(self, **changes) -> tuple[FeatureFile, ...]:
        arguments = dict(root=self.root, cases=self.train, split="train", pins=self.pins, verification=self.receipt)
        files: tuple[FeatureFile, ...] = open_features(**{**arguments, **changes})
        return files


def make_store(root: Path, *, views: int, frames: int = FRAMES) -> Store:
    saved = []
    for index in range(views + 1):
        xy, features = readable_ball(index, frames=frames)
        split = "train" if index else "val"
        saved.append((case(f"clip_{index:03d}", "cam0", xy), split, features))
    pins = write_features(root / "features", saved)
    receipt = save_json(verify_split(root / "features", "train", pins=pins), root / "verified.json")
    return Store(root / "features", pins, tuple(view for view, _, _ in saved[1:]), saved[0][0], receipt)


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return make_store(tmp_path, views=1, frames=5)


def test_parts_of_a_file_are_the_same_steps_as_the_whole_file(store):
    (file,) = store.open()
    whole = file.read_verified()
    assert whole.shape == (3, 6, 10, 16) and whole.dtype == torch.bfloat16
    _, features = readable_ball(1, frames=5)
    assert torch.equal(whole, features.to(torch.bfloat16))
    for steps in ([0, 2], [1, 2], [0, 1, 2]):
        assert torch.equal(file.read_pairs(np.array(steps)), whole[steps])
    with pytest.raises(ValueError, match="inside the file"):
        file.read_pairs(np.array([2, 3]))


def test_other_views_splits_times_and_shapes_are_refused(store, tmp_path):
    with pytest.raises(ValueError, match="'test'"):
        store.open(split="test")
    with pytest.raises(ValueError, match="'test'"):
        verify_split(store.root, "test", pins=store.pins)
    with pytest.raises(ValueError, match="not a train view"):
        store.open(cases=(store.val,))  # a val view must not reach the training
    with pytest.raises(ValueError, match="not a train view"):
        store.open(cases=(replace(store.train[0], clip="clip_900"),))
    (view,) = store.train
    with pytest.raises(ValueError, match="different source frames"):
        store.open(cases=(replace(view, frame=view.frame + 1),))
    # Consistent digests of features that hold one time step too few.
    _, features = readable_ball(1, frames=5)
    pins = write_features(tmp_path / "short", [(view, "train", features[:2])])
    with pytest.raises(ValueError, match="expected features"):
        open_features(tmp_path / "short", (view,), "train", pins=pins)


def test_another_version_or_changed_bytes_are_refused(store):
    with pytest.raises(ValueError, match="SHA-256"):
        store.open(pins=replace(store.pins, manifest_sha256="0" * 64))
    with pytest.raises(ValueError, match="not the other"):
        store.open(pins=replace(store.pins, version="other"))
    (file,), (unverified,) = store.open(), store.open(verification=None)
    with pytest.raises(ValueError, match="verify the file"):
        unverified.read_pairs(np.array([0]))
    data = bytearray(file.path.read_bytes())
    data[-1] ^= 1
    file.path.write_bytes(data)
    with pytest.raises(ValueError, match="changed after its verification"):
        file.read_pairs(np.array([0]))
    with pytest.raises(ValueError, match="changed after its verification"):
        store.open()
    with pytest.raises(ValueError, match="SHA-256"):
        unverified.read_verified()
    with pytest.raises(ValueError, match="checksum"):
        verify_split(store.root, "train", pins=store.pins)
    file.path.write_bytes(data[:-2])
    with pytest.raises(ValueError, match="file length"):
        store.open(verification=None)


CONFIG = TrainingConfig(
    seed=42, updates=200, batch_pairs=8, buffer_pairs=64, warmup_updates=20, learning_rate=1e-2,
    sigma_ratio=0.03, decoder_channels=16, memory_reserve_gib=0.0,
)


def run(store: Store, output: Path, config: TrainingConfig = CONFIG, stop: int | None = None) -> list[float]:
    """Train on the views of the store; return the loss of every update."""
    train_decoder(
        store.open(), [pair_targets(view, (24, 40)) for view in store.train], config, pins=store.pins,
        output=output, device=CPU, provenance={}, stop_after_update=stop,
    )
    return [json.loads(line)["loss"] for line in (output / "train.jsonl").read_text().splitlines()]


def test_the_decoder_finds_both_points_of_unseen_pairs(tmp_path):
    store, output = make_store(tmp_path, views=6), tmp_path / "run"
    losses = run(store, output)
    assert np.mean(losses[-20:]) < 0.25 * np.mean(losses[:20])
    digest = json.loads((output / "summary.json").read_text())["weights"]["sha256"]
    model = load_decoder(output / "decoder.pt", digest, store.pins)
    (file,) = store.open(cases=(store.val,), split="val", verification=None)
    xy, score = predict_points(model, file.read_verified(), FRAMES, device=CPU, batch=16)
    assert xy.shape == (FRAMES, 2) and score.shape == (FRAMES,)
    error = np.linalg.norm(xy - store.val.xy, axis=1)
    # A feature cell is 192 x 180 px. The two points of a pair are unrelated.
    assert np.median(error[::2]) < 96 and np.median(error[1::2]) < 96
    swapped = np.linalg.norm(xy[:-1:2] - store.val.xy[1::2], axis=1)
    assert np.median(swapped) > 300
    with pytest.raises(ValueError, match="other features"):
        load_decoder(output / "decoder.pt", digest, replace(store.pins, version="other"))
    with pytest.raises(ValueError, match="SHA-256"):
        load_decoder(output / "decoder.pt", "0" * 64, store.pins)


def test_a_trial_repeats_the_start_of_the_run_and_reports_no_weights(tmp_path):
    store = make_store(tmp_path, views=2, frames=33)
    config = replace(CONFIG, updates=6, warmup_updates=2, buffer_pairs=20)
    losses = run(store, tmp_path / "run", config)
    trial = run(store, tmp_path / "trial", replace(config, prefetch_chunks=4), stop=3)
    np.testing.assert_allclose(trial, losses[:3], rtol=1e-5)
    assert run(store, tmp_path / "other", replace(config, seed=43), stop=1) != trial[:1]
    assert sorted(path.name for path in (tmp_path / "trial").iterdir()) == ["run.json", "summary.json", "train.jsonl"]
    summary = json.loads((tmp_path / "trial/summary.json").read_text())
    assert summary["updates"] == 3 and summary["planned_updates"] == 6 and not summary["complete"]
    assert 0 <= summary["data_wait_ratio"] < 1 and summary["process_seconds"] > summary["fill_seconds"] > 0
    assert json.loads((tmp_path / "run/run.json").read_text())["data"]["teacher_points"] == 2 * 33
    with pytest.raises(FileExistsError):
        run(store, tmp_path / "trial", config, stop=1)


def test_a_run_that_cannot_start_leaves_no_output(store, tmp_path):
    small = replace(CONFIG, batch_pairs=1, chunk_pairs=1, updates=2, warmup_updates=0)
    with pytest.raises(ValueError, match="exceeds the 3 pairs"):
        run(store, tmp_path / "run", replace(small, buffer_pairs=4))
    with pytest.raises(MemoryError, match="stay reserved"):
        run(store, tmp_path / "run", replace(small, buffer_pairs=3, memory_reserve_gib=1e6))
    assert not (tmp_path / "run").exists()


@pytest.fixture
def match(tmp_path: Path) -> SmallMatch:
    return small_match(tmp_path)


def test_the_public_commands_connect_the_annotation_to_the_shared_predictions(match, tmp_path, monkeypatch):
    views = [
        (view, split, readable_ball(index, frames=len(view.frame))[1])
        for split in ("train", "val")
        for index, view in enumerate(load_cases(match.dataset, match.timeline, split, pins=match.pins))
    ]
    pins = write_features(tmp_path / "features", views)
    for module in (train_cli, predict_cli):
        original = module.main
        monkeypatch.setattr(module, "main", lambda original=original: original(pins=match.pins, feature_pins=pins))

    def call(entry, *arguments: object) -> None:
        monkeypatch.setattr("sys.argv", ["ball", *map(str, arguments)])
        entry.main()

    receipt, output = tmp_path / "receipt.json", tmp_path / "outputs"
    features = ("--features", tmp_path / "features")
    data = ("--dataset", match.dataset, "--timeline", match.timeline)
    call(train, "--stage", "vjepa", "verify", *features, "--output", receipt)
    recipe = (
        *features, *data, "--verification", receipt, "--device", "cpu", "--seed", 42, "--updates", 2,
        "--warmup-updates", 1, "--batch-pairs", 2, "--buffer-pairs", 3, "--chunk-pairs", 2,
        "--decoder-channels", 4, "--memory-reserve-gib", 0,
    )
    call(train, "--stage", "vjepa", "trial", *recipe, "--stop-after-update", 1, "--output", output / "trial")
    call(train, "--stage", "vjepa", "fit", *recipe, "--output", output / "fit")
    recorded = json.loads((output / "fit/run.json").read_text())
    assert recorded["data"]["observed_points"] == 3 and recorded["config"]["updates"] == 2
    assert recorded["provenance"]["dataset_digest"] == match.pins.dataset_digest

    weights = json.loads((output / "fit/summary.json").read_text())["weights"]
    call(evaluate, "--mode", "vjepa", *features, *data, "--checkpoint", output / "fit/decoder.pt",
         "--checkpoint-sha256", weights["sha256"], "--model", "vjepa-s42", "--device", "cpu",
         "--output", output / "predictions")
    cases = load_cases(match.dataset, match.timeline, "val", pins=match.pins)
    predictions = read_predictions(output / "predictions", cases, pins=match.pins)
    assert predictions.manifest["checkpoint"]["sha256"] == weights["sha256"]
    assert predictions.manifest["settings"]["features_manifest_sha256"] == pins.manifest_sha256
    assert all(points.valid.all() for points in predictions.points.values())
