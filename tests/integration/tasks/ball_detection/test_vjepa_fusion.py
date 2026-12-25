"""E006 of #4894 from the training windows to the saved predictions, on a small match."""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.tasks.ball_detection.data.datasets.contracts import clip_paths
from src.tasks.ball_detection.data.windows.all_frames import AllFrameWindowConfig
from src.tasks.ball_detection.evaluation.top_point import scoring
from src.tasks.ball_detection.evaluation.top_point.cases import Case, load_cases
from src.tasks.ball_detection.evaluation.top_point.predictions import read_predictions
from src.tasks.ball_detection.evaluation.top_point.scene_detector import (
    predict as predict_scene,
)
from src.tasks.ball_detection.evaluation.top_point.scene_detector import (
    scene_configuration,
)
from src.tasks.ball_detection.scripts import evaluate, train
from src.tasks.ball_detection.training.temporal.match_windows import (
    clip_id,
    prepare_match_windows,
)
from src.tasks.ball_detection.vjepa.features import (
    FeatureFile,
    FeaturePins,
    open_features,
    verify_split,
)
from src.tasks.ball_detection.vjepa.fusion import predict_cli, train_cli
from src.tasks.ball_detection.vjepa.fusion.cnn import FrozenCNN
from src.tasks.ball_detection.vjepa.fusion.data import (
    FusionBuffer,
    TrainingView,
    decode_images,
    read_chunk,
    training_views,
    verify_images,
)
from src.tasks.ball_detection.vjepa.fusion.decoder import AdapterConfig, build_arms
from src.tasks.ball_detection.vjepa.fusion.inference import OUTPUTS, predict_view, turns
from src.tasks.ball_detection.vjepa.mixing import plan_chunks
from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionConfig
from src.utils.io import save_json
from tests.support.tasks.ball_detection.fusion import UnsavedCNN, scene_detector
from tests.support.tasks.ball_detection.match_training import (
    CLIPS,
    FRAMES,
    STORED,
    TABLE_FRAMES,
    TAUGHT_FRAMES,
    TrainingMatch,
    training_match,
)
from tests.support.tasks.ball_detection.vjepa import write_features

pytestmark = pytest.mark.integration
CPU = torch.device("cpu")
IMAGE = STORED[::-1]
GRID, CHANNELS = (2, 3), 4


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    """These tensors are tiny; on a busy machine more threads only wait for each other."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@dataclass(frozen=True)
class Setup:
    match: TrainingMatch
    videos: Path
    windows: Path
    images: Path  # verification of the training images
    features: Path
    verification: Path
    pins: FeaturePins
    cnn: dict[int, FileRef]  # one detector per seed

    def cases(self, split: str) -> tuple[Case, ...]:
        cases: tuple[Case, ...] = load_cases(self.match.dataset, self.match.timeline, split, pins=self.match.pins)
        return cases

    def files(self, split: str) -> tuple[FeatureFile, ...]:
        files: tuple[FeatureFile, ...] = open_features(
            self.features, self.cases(split), split, pins=self.pins,
            verification=self.verification if split == "train" else None,
        )
        return files


def code(view: int, pairs: int) -> torch.Tensor:
    """V-JEPA features whose channels hold the view and the time step."""
    values = torch.zeros((pairs, *GRID, CHANNELS))
    values[..., 0], values[..., 1] = view + 1, torch.arange(pairs)[:, None, None]
    return values


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> Setup:
    root = tmp_path_factory.mktemp("fusion")
    videos = root / "clips"
    match = training_match(root, clips=(*CLIPS, ("clip_003", "val")), videos=videos)
    prepare_match_windows(
        match.dataset, match.timeline, root / "windows", config=AllFrameWindowConfig(32), pins=match.pins
    )
    windows = root / "windows/train_T32.json"
    views = [
        (case, split, code(index, (len(case.frame) + 1) // 2)) for split in ("train", "val")
        for index, case in enumerate(load_cases(match.dataset, match.timeline, split, pins=match.pins))
    ]
    pins = write_features(root / "features", views)
    return Setup(
        match, videos, windows, save_json(verify_images(windows), root / "images.json"), root / "features",
        save_json(verify_split(root / "features", "train", pins=pins), root / "features.json"), pins,
        {seed: scene_detector(root / f"cnn-s{seed}.pt", image_size=IMAGE, seed=seed) for seed in (42, 43)},
    )


@pytest.fixture(scope="module")
def cnn(setup: Setup) -> FrozenCNN:
    return FrozenCNN(setup.cnn[42], device=CPU, compile_mode="off")


@pytest.fixture(scope="module")
def views(setup: Setup) -> tuple[TrainingView, ...]:
    opened: tuple[TrainingView, ...] = training_views(setup.windows, setup.images, setup.cases("train"), 32)
    return opened


def test_the_restored_cnn_is_frozen_and_equals_the_one_of_the_unit_tests(cnn):
    """The unit tests build it in memory, so this is where its constructor is checked."""
    unsaved = UnsavedCNN(image_size=IMAGE, seed=42)
    weights, expected = cnn.detector.state_dict(), unsaved.detector.state_dict()
    assert weights.keys() == expected.keys() and all(torch.equal(weights[key], expected[key]) for key in weights)
    for one in (cnn, unsaved):
        assert not any(module.training for module in one.detector.modules())
        assert not any(parameter.requires_grad for parameter in one.detector.parameters())
    for name in ("image_size", "frames", "device", "level_shapes"):
        assert getattr(cnn, name) == getattr(unsaved, name)
    rgb = torch.randint(0, 256, (32, 3, *IMAGE), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    for level, reference in zip(cnn.encode(rgb), unsaved.encode(rgb), strict=True):
        assert torch.equal(level, reference)


def expected_levels(setup: Setup, cnn: FrozenCNN, case: Case) -> list[torch.Tensor]:
    """The detector's own encoder on every scene window of a training view, from its stored JPEGs."""
    shard, index = (setup.match.dataset / name for name in clip_paths(clip_id(case)))
    with np.load(index) as data:
        parts = [slice(start, start + size) for start, size in zip(data["offset"], data["length"], strict=True)]
    raw = np.frombuffer(shard.read_bytes(), np.uint8)
    images = np.stack([np.asarray(cv2.imdecode(raw[part], cv2.IMREAD_COLOR)) for part in parts])
    rgb = torch.from_numpy(images[..., ::-1].transpose(0, 3, 1, 2).copy())
    result = [torch.empty((FRAMES, *shape)) for shape in cnn.level_shapes]
    starts = range(0, FRAMES - 31, 16)
    with torch.no_grad():
        windows = {s: cnn.detector.encoder(cnn.detector.mdd(rgb[None, s:s + 32])) for s in starts}
    for frame in range(FRAMES):
        owner = min((s for s in starts if s <= frame < s + 32), key=lambda s: (abs(frame - s - 15.5), s))
        for level, values in zip(result, windows[owner], strict=True):
            level[frame] = values[0, frame - owner]
    return result


def test_every_training_row_holds_one_source_frame_in_all_of_its_parts(setup, cnn, views):
    """The V-JEPA time step, the CNN features and the point agree on the view and the source frame."""
    cases, files = setup.cases("train"), setup.files("train")
    chunks = plan_chunks([view.targets for view in views], 16)
    pairs = sum(len(chunk.pairs) for chunk in chunks)
    buffer = FusionBuffer(pairs, (*GRID, CHANNELS), cnn.level_shapes)
    for chunk in chunks:
        read = read_chunk(chunk, files, views, cnn.frames)
        buffer.insert(read.pairs, cnn.encode_frames(read.plan, decode_images(read.jpegs, IMAGE, CPU)))
    batch = buffer.take(42, 0, buffer.allocate(4 * len(TAUGHT_FRAMES), pin=False))  # all taught frames
    expected = [expected_levels(setup, cnn, case) for case in cases]
    seen = set()
    for row in range(len(batch.uv)):
        view, step = (int(value) for value in batch.saved[row, 0, 0, :2] - torch.tensor([1.0, 0.0]))
        frame = TABLE_FRAMES[2 * step + int(batch.second[row])]
        seen.add((view, frame))
        position = [(400 + 120 * view + 5 * frame) / 1919, (300 + 2 * frame) / 1079]
        np.testing.assert_allclose(batch.uv[row], position, atol=1e-6)
        for level, reference in zip(batch.levels, expected[view], strict=True):
            torch.testing.assert_close(level[row].float(), reference[frame], rtol=1e-2, atol=1e-2)
            distance = (reference - level[row].float()).flatten(1).norm(dim=1)
            assert int(distance.argmin()) == frame  # no other native frame is as close
    assert seen == {(view, frame) for view in range(4) for frame in TAUGHT_FRAMES}


def test_other_windows_teachers_or_changed_images_are_refused(setup, tmp_path):
    cases = setup.cases("train")
    with pytest.raises(ValueError, match="other views"):
        training_views(setup.windows, setup.images, cases[:-1], 32)
    with pytest.raises(ValueError, match="another window length"):
        training_views(setup.windows, setup.images, cases, 64)
    # Every second source frame instead of the frames of the input table.
    wrong = (replace(cases[0], frame=2 * np.arange(len(cases[0].frame))), *cases[1:])
    with pytest.raises(ValueError, match="teach other frames"):
        training_views(setup.windows, setup.images, wrong, 32)
    record = json.loads(setup.images.read_text())
    for changes, message in (
        (dict(windows_sha256="0" * 64), "not an image verification"),
        (dict(files={**record["files"], clip_id(cases[0]): [0, 0, 0, 0]}), "changed after its verification"),
    ):
        with pytest.raises(ValueError, match=message):
            training_views(setup.windows, save_json({**record, **changes}, tmp_path / "record.json"), cases, 32)


def small_images(config: BallDetectionConfig, **changes) -> BallDetectionConfig:
    """The scene configuration admits only 1280x720, which is slow on the CPU."""
    small = replace(config, **changes)
    object.__setattr__(small, "image_size", IMAGE)
    return small


@pytest.fixture(scope="module")
def detector(setup: Setup) -> BallDetectionConfig:
    config, _ = scene_configuration(setup.cnn[42])
    return small_images(config, device="cpu", precision="fp32", compile_mode="off")


def test_untrained_arms_repeat_the_scene_pipeline_and_the_control_takes_another_clip(setup, cnn, detector):
    case = setup.cases("val")[0]
    ((_, scene),) = predict_scene(detector, setup.videos, (case,))
    video = setup.videos / case.clip / "media" / f"{case.camera}.mp4"
    arms = build_arms(cnn, AdapterConfig(GRID, CHANNELS, 8))
    own, donor = code(0, 41), code(6, 7)  # a shorter clip starts again
    result = predict_view(cnn, arms, detector, case, video, own, donor)
    assert result.keys() == set(OUTPUTS)
    for points in result.values():
        assert points.frame.tolist() == TABLE_FRAMES
        # The pipeline decodes all 32 frames of a window at once; that changes the last digits.
        np.testing.assert_allclose(points.xy, scene.xy, atol=0.01)
        np.testing.assert_allclose(points.score, scene.score, atol=1e-5)
        np.testing.assert_array_equal(points.xy, result["cnn"].xy)
        np.testing.assert_array_equal(points.score, result["cnn"].score)
    with pytest.raises(ValueError, match="another image size"):
        predict_view(cnn, arms, replace(detector, image_size=(720, 1280)), case, video, own, donor)

    # Record what the second arm receives for each output.
    received: list[tuple[torch.Tensor, torch.Tensor]] = []
    adapter = arms["cnn-vjepa"].adapter
    assert adapter is not None
    adapter.register_forward_pre_hook(lambda _, inputs: received.append(inputs))
    predict_view(cnn, arms, detector, case, video, own, donor)
    for offset, view, length in ((0, 1, 41), (1, 7, 7)):
        saved = torch.cat([features[:, 0, 0] for features, _ in received[offset::2]])
        second = torch.cat([place for _, place in received[offset::2]])
        steps = torch.arange(len(TABLE_FRAMES))
        assert saved[:, 0].unique().tolist() == [view]
        assert torch.equal(saved[:, 1], (steps // 2 % length).float()) and torch.equal(second, steps % 2)


def test_the_control_uses_the_next_clip_of_the_same_camera():
    cases = [
        Case(clip, camera, np.arange(2), np.zeros((2, 2)), "0" * 64, 2, 60.0)
        for clip in ("clip_009", "clip_002", "clip_005") for camera in ("cam0", "cam1")
    ]
    file = FeatureFile(Path("features"), "0" * 64, (1, *GRID, CHANNELS), 0, None)
    plan = turns(cases, [file] * 6)
    assert [[(turn.case.key, turn.donor.key) for turn in views] for views in plan] == [
        [((a, camera), (b, camera)) for a, b in
         (("clip_002", "clip_005"), ("clip_005", "clip_009"), ("clip_009", "clip_002"))]
        for camera in ("cam0", "cam1")
    ]
    with pytest.raises(ValueError, match="two different clips"):
        turns(cases[:2], [file] * 2)


RECIPE = (
    "--batch-frames", 8, "--microbatch-frames", 4, "--buffer-pairs", 32, "--chunk-pairs", 8, "--adapter-width", 4,
    "--memory-reserve-gib", 0, "--sigma-ratio", 0.1,
)


def test_the_public_commands_give_two_comparable_seeds_of_every_output(setup, tmp_path, monkeypatch):
    for module in (train_cli, predict_cli):
        original = module.main
        monkeypatch.setattr(
            module, "main", lambda original=original: original(pins=setup.match.pins, feature_pins=setup.pins)
        )

    def configuration(reference: FileRef):
        config, settings = scene_configuration(reference)
        return small_images(config), settings

    monkeypatch.setattr(predict_cli, "scene_configuration", configuration)

    def call(entry, *arguments: object) -> None:
        monkeypatch.setattr("sys.argv", ["ball", *map(str, arguments)])
        entry.main()

    images = tmp_path / "images.json"
    call(train, "--stage", "vjepa_fusion", "verify-images", "--windows", setup.windows, "--output", images)
    data = ("--features", setup.features, "--dataset", setup.match.dataset, "--timeline", setup.match.timeline,
            "--device", "cpu", "--compile-mode", "off")
    for seed, reference in setup.cnn.items():
        cnn = ("--cnn", reference.path, "--cnn-sha256", reference.sha256)
        fit = (*data, *cnn, *RECIPE, "--windows", setup.windows, "--image-verification", images,
               "--verification", setup.verification, "--seed", seed)
        if seed == 42:
            call(train, "--stage", "vjepa_fusion", "trial", *fit, "--stop-after-update", 2, "--run-seconds", 1e6,
                 "--output", tmp_path / "trial")
            trial = json.loads((tmp_path / "trial/summary.json").read_text())
            assert trial["updates_by_rule"] == trial["updates_for_uses"] == 390  # 10 x 312 points / 8
            assert not trial["complete"] and "weights" not in trial and trial["projected_uses_per_point"] == 10
        run = tmp_path / f"s{seed}"
        call(train, "--stage", "vjepa_fusion", "fit", *fit, "--updates", 3, "--output", run)
        if seed == 42:
            assert first_losses(run)[0] == first_losses(tmp_path / "trial")[0]
        weights = json.loads((run / "summary.json").read_text())["weights"]
        call(evaluate, "--mode", "vjepa_fusion", *data, *cnn, "--videos", setup.videos, "--checkpoint", run / "arms.pt",
             "--checkpoint-sha256", weights["sha256"], "--model", "e006", "--output", tmp_path / f"val-s{seed}")

    recipe = json.loads((tmp_path / "s42/run.json").read_text())
    assert recipe["data"]["teacher_points"] == 4 * len(TAUGHT_FRAMES) and recipe["augmentation"] is None
    cases = setup.cases("val")
    runs = {
        name: [read_predictions(tmp_path / f"val-s{seed}" / name, cases, pins=setup.match.pins) for seed in setup.cnn]
        for name in OUTPUTS
    }
    assert [run.manifest["model"] for run in runs["cnn"]] == ["e006-cnn-s42", "e006-cnn-s43"]
    strata = {
        case.key: dict.fromkeys(("court_half", "wrist"), np.full(len(case.frame), "unknown")) for case in cases
    }
    # The scorer refuses a side whose runs are not seeds of one detector.
    result = scoring.compare(runs["cnn"], runs["cnn-vjepa"], cases, strata, pins=setup.match.pins)
    assert result["groups"]["overall"]["points"] == 8 * 79
    with pytest.raises(ValueError, match="settings.output"):
        scoring.compare([runs["cnn"][0], runs["cnn-vjepa"][1]], runs["cnn"], cases, strata, pins=setup.match.pins)


def first_losses(run: Path) -> list[float]:
    return [json.loads(line)["cnn-vjepa_loss"] for line in (run / "train.jsonl").read_text().splitlines()]
