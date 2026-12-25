"""Run real stage adapters through a multi-clip plan and artifact store on CPU."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from src.submodules.configuration import RFDetrRuntimeConfig, RTMPoseRuntimeConfig
from src.submodules.models import (
    PersonDetectionResult,
    RFDetrPersonDetector,
    RTMPoseXPose2D,
)
from src.submodules.models.dino.person_detector import DinoPreparedFrame
from src.tasks.ball_detection.inference.x3d_dpt import X3DDPTPredictor
from src.tasks.ball_detection.model_io.contracts import (
    BallCandidateConfig,
    BallPrediction,
)
from src.tasks.ball_detection.models.mdd import MDDDPTDetector
from src.tennis_scene.pipeline.components.ball import ball_detection
from src.tennis_scene.pipeline.components.ball.ball_detection import (
    BallDetectionInput,
    BallDetectionModule,
)
from src.tennis_scene.pipeline.components.body import hmr2_features
from src.tennis_scene.pipeline.components.body.hmr2_features import HMR2FeaturesModule
from src.tennis_scene.pipeline.components.people import (
    person_detection,
    person_features,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionModule,
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.contracts import AssemblyContext, ClipSource, SourceVideo
from src.tennis_scene.pipeline.input_assembly.preprocessing import (
    CourtDetectionInputAssembler,
    PersonDetectionInputAssembler,
)
from src.tennis_scene.pipeline.runtime.batching import (
    BatchAdapter,
    BatchConfig,
    BatchJob,
    BatchMemoryLimit,
    BatchSizes,
    SourceMemory,
    WorkingMemory,
    drain_batch_jobs,
)
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ComponentNode,
    ExecutionPlan,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceRuntime,
    ModelSpec,
    NodeKey,
    model_identities,
)
from src.tennis_scene.pipeline.runtime.model_assets import PeopleModelConfig
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.utils.inference_recording import InferenceRecorder
from src.utils.io import json_value
from src.utils.video import FramePacket, VideoReadError
from src.utils.video.reader import OpenCVDecodeIdentity
from src.utils.video.transforms import BgrToRgbUint8Transform
from src.utils.video.types import TemporalWindow
from tests.support.tasks.ball_detection.temporal import small_model
from tests.unit.tennis_scene.pipeline.components.test_ball_detection import _prediction
from tests.unit.tennis_scene.pipeline.components.test_hmr2_features import (
    asymmetric_selection,
)
from tests.unit.tennis_scene.pipeline.components.test_person_features import (
    inputs as feature_inputs,
)
from tests.unit.tennis_scene.pipeline.config_factories import (
    fake_encoder_spec,
    make_ball_config,
    make_people_config,
    make_x3d_ball_config,
)


def _drain(adapter: BatchAdapter, model: Any, inputs: dict[NodeKey, Any], size: int, *,
           max_bytes: int | None = None) -> dict[NodeKey, Any]:
    config = BatchConfig(enabled=True, sizes=replace(BatchSizes(), **{adapter.batch_model: size}))
    if max_bytes is not None:
        config = replace(config, max_working_bytes=max_bytes)
    budget = WorkingMemory(config.max_working_bytes)
    spec = ModelSpec(adapter.batch_model, {}, "fake", "cpu", "float32", {}, lambda: model)
    outputs: dict[NodeKey, Any] = {}

    def fail(_: NodeKey, error: Exception) -> None:
        raise error

    with InferenceRuntime({key: {adapter.batch_alias: spec} for key in inputs}) as runtime, runtime.batch(tuple(inputs)) as borrowers:
        jobs = []
        for key, item in inputs.items():
            memory = SourceMemory(budget)
            jobs.append(BatchJob(key, None, adapter, borrowers[key], adapter.open_batch(key[0], item, borrowers[key], memory), memory))
        drain_batch_jobs(jobs, config, budget, complete=outputs.__setitem__, fail=fail)
    assert budget.used == 0 and all(job.source is None for job in jobs)
    assert budget.peak <= config.max_working_bytes
    return outputs


def _default_people(root: Path) -> PeopleModelConfig:
    """RF-DETR-L and RTMPose-X, the models that the pipeline uses unless told otherwise."""
    people = make_people_config(root)
    runtime = replace(people.runtime, rfdetr_l=RFDetrRuntimeConfig(.3, 2, "fp32", ()),
                      rtmpose_x=RTMPoseRuntimeConfig(False, 4, "fp32", ()))
    return replace(people, runtime=runtime, detector="rfdetr-l", pose="rtmpose-x",
                   rfdetr_checkpoint=root / "rfdetr.pth", rtmpose_checkpoint=root / "rtmpose.pth")


@pytest.mark.parametrize("size", [1, 2, 3])
def test_rfdetr_boxes_return_to_the_frame_that_shows_the_person(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int,
) -> None:
    """The network sees a person whose place is the brightness of the picture. Black shows none."""
    shades = {"cam0": (40, 0, 80, 120), "cam1": (200, 160, 0, 240)}
    videos = {name: SourceVideo(name, tmp_path / name, name, 4, 30., 255, 60) for name in shades}

    def read(path: Path, *, max_frames: int) -> Iterator[SimpleNamespace]:
        for frame, shade in enumerate(shades[path.name][:max_frames]):
            yield SimpleNamespace(index=frame, frame=np.full((60, 255, 3), shade, np.uint8))

    batches: list[int] = []

    def forward(pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batches.append(len(pixels))
        shade = pixels[:, 0, 0, 0] * .229 + .485  # of 1, which is also the width of a picture
        boxes = torch.full((len(pixels), 300, 4), .1)
        boxes[:, 0, 0] = shade
        logits = torch.full((len(pixels), 300, 91), -10.)
        logits[:, 0, 1] = torch.where(shade > .1, 5., -10.)
        return boxes, logits

    detector = RFDetrPersonDetector(tmp_path / "rfdetr.pth", device="cpu")
    monkeypatch.setattr(detector, "load", lambda: None)
    monkeypatch.setattr(detector, "_forward", forward)
    monkeypatch.setattr(person_detection, "OpenCVVideoFrameReader", read)
    module = PersonDetectionModule(_default_people(tmp_path))
    inputs = {("clip", name): person_detection.PersonDetectionInput(video) for name, video in videos.items()}
    outputs = _drain(module, detector, inputs, size)

    assert batches == {1: [1] * 8, 2: [2] * 4, 3: [3, 3, 2]}[size]
    for name, seen in shades.items():
        found = outputs["clip", name]
        assert np.diff(found.frame_offsets).tolist() == [int(shade > 0) for shade in seen]
        middle = found.boxes_xyxy[:, [0, 2]].mean(axis=1)
        np.testing.assert_allclose(middle, [shade for shade in seen if shade], atol=1e-3)


@pytest.mark.parametrize("size", [1, 3, 4])
def test_rtmpose_joints_return_to_the_person_that_the_crop_shows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int,
) -> None:
    """The confidence is the brightness of the crop, the place is the middle of the box."""
    shades = {"cam0": (40, 80), "cam1": (160, 240)}
    offsets, rows = np.array([0, 2, 2, 3]), np.array([3, 8, 11])  # the second frame is empty
    boxes: np.ndarray = np.array([[2, 4, 14, 20], [30, 4, 42, 20], [6, 8, 18, 24]], np.float32)

    def read(path: Path, *, max_frames: int, expected_decoder: None) -> Iterator[SimpleNamespace]:
        first, last = shades[path.name]
        for frame, shade in enumerate((first, 0, last)[:max_frames]):
            yield SimpleNamespace(index=frame, frame=np.full((30, 50, 3), shade, np.uint8))

    batches: list[int] = []

    def forward(pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batches.append(len(pixels))
        peak = pixels[:, 0, 192, 144] * 58.395 + 123.675
        x, y = torch.zeros((len(pixels), 26, 576)), torch.zeros((len(pixels), 26, 768))
        x[:, :, 288] = y[:, :, 384] = peak[:, None]
        return x, y

    model = RTMPoseXPose2D(tmp_path / "rtmpose.pth", device="cpu", batch_size=4, flip_test=False)
    monkeypatch.setattr(model, "load", lambda: None)
    monkeypatch.setattr(model, "_forward", forward)
    monkeypatch.setattr(person_features, "OpenCVVideoFrameReader", read)
    module = person_features.PersonPoseFeaturesModule(_default_people(tmp_path))
    monkeypatch.setattr(module, "cache_identity", lambda: {})
    inputs = {}
    for camera, name in enumerate(shades):
        moved = boxes + np.array([camera, 0, camera, 0], np.float32)
        found = PersonDetectionOutput(name, offsets, moved, np.ones(3, np.float32), rows)
        video = SourceVideo(name, tmp_path / name, name, 3, 30., 50, 30)
        inputs["clip", name] = person_features.PersonFeaturesInput(video, found)
    outputs = _drain(module, model, inputs, size)

    assert batches == {1: [1] * 6, 3: [3, 3], 4: [4, 2]}[size]
    for camera, (first, last) in enumerate(shades.values()):
        keypoints = outputs["clip", f"cam{camera}"].keypoints
        expected = [[8 + camera, 12, first], [36 + camera, 12, first], [12 + camera, 16, last]]
        np.testing.assert_allclose(keypoints, np.repeat(np.array(expected)[:, None], 17, axis=1), atol=1e-3)


@pytest.mark.parametrize(("held", "groups"), [
    (0, [["a0", "a1", "a2", "b0"], ["b1", "b2"]]),
    (20_000_000, [["a0", "a1"], ["a2", "b0"], ["b1", "b2"]]),
    (90_000_000, [["a0"], ["a1"], ["a2"], ["b0"], ["b1"], ["b2"]]),
])
def test_cameras_of_a_clip_share_batches_as_long_as_the_memory_suffices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: int, groups: list[list[str]],
) -> None:
    """``held`` is what a source keeps until its end. Four of them may exceed the limit of 100 MB."""
    shades = {f"{clip}{camera}": 20 * index + 20 for index, (clip, camera) in enumerate(
        (clip, camera) for clip in "ab" for camera in range(3))}
    opened: list[list[str]] = []

    class Detector:
        def predict_prepared_batch(self, frames: Sequence[DinoPreparedFrame]) -> list[PersonDetectionResult]:
            shown = [round((float(item.pixels[0, 0, 0]) * .229 + .485) * 255) for item in frames]
            return [PersonDetectionResult(np.array([[0, 0, shade, 1]], np.float32), np.ones(1, np.float32))
                    for shade in shown]

    class Component(PersonDetectionModule):
        def model_specs(self) -> dict[str, ModelSpec[Detector]]:
            return {"detector": ModelSpec("dino", {}, "fake", "cpu", "float32", {}, Detector)}

        def open_batch(self, clip_id: str, inputs: Any, models: Any, memory: SourceMemory) -> Any:
            if memory.budget.used == 0:
                opened.append([])
            opened[-1].append(inputs.video.path.name)
            memory.reserve(held)
            return super().open_batch(clip_id, inputs, models, memory)

    def read(path: Path, *, max_frames: int) -> Iterator[SimpleNamespace]:
        return iter([SimpleNamespace(index=0, frame=np.full((16, 32, 3), shades[path.name], np.uint8))])

    monkeypatch.setattr(person_detection, "OpenCVVideoFrameReader", read)
    people = make_people_config(tmp_path)
    runtime = replace(people.runtime, dino_detector=replace(people.runtime.dino_detector, short_side=8, max_long_side=16))
    component = Component(replace(people, runtime=runtime))
    settings = {"models": model_identities(component.model_specs(), lambda path: {})}
    executions = []
    for clip in "ab":
        videos = tuple(SourceVideo(f"cam{camera}", tmp_path / f"{clip}{camera}", f"{clip}{camera}", 1, 30., 32, 16)
                       for camera in range(3))
        source = ClipSource(clip, videos)
        nodes = tuple(ComponentNode(f"person_detection/{video.camera_id}", component, component.io,
                                    PersonDetectionInputAssembler(), {}, AssemblyContext(source, video.camera_id),
                                    settings, "test") for video in videos)
        executions.append(ClipExecution(clip, nodes, ClipStore(tmp_path / "scenes" / clip, json_value(source))))
    executor = PlanExecutor(ExecutionPlan(executions), batching=BatchConfig(
        enabled=True, sizes=replace(BatchSizes(), dino=4), max_working_bytes=100_000_000))
    executor.run()

    assert opened == groups
    assert executor.working_memory.used == 0
    for (clip, node), reference in executor.plan.references.items():
        assert reference is not None
        assert executor.output((clip, node)).boxes_xyxy.tolist() == [[0, 0, shades[clip + node[-1]], 1]]


def test_dino_batches_only_compatible_sources_and_preserves_every_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    videos = {}
    packets = {}
    for clip, frames, shape, values in (
        ("a", 3, (20, 30), ((11, 0, 13), (21, 22, 0))),
        ("b", 2, (40, 60), ((31, 0), (41, 42))),
        ("c", 1, (16, 32), ((51,), (61,))),
    ):
        height, width = shape
        videos[clip] = tuple(SourceVideo(f"cam{camera}", tmp_path / f"{clip}-{camera}.mp4",
                                       f"{clip}-{camera}", frames, 30., width, height)
                             for camera in range(2))
        for video, codes in zip(videos[clip], values, strict=True):
            packets[video.path] = [SimpleNamespace(index=i, frame=np.full((*shape, 3), code, np.uint8))
                                   for i, code in enumerate(codes)]
    monkeypatch.setattr(person_detection, "OpenCVVideoFrameReader", lambda path, **kw: iter(packets[path]))
    batches: list[list[int]] = []

    class Detector:
        def predict_prepared_batch(self, frames: Sequence[DinoPreparedFrame]) -> list[PersonDetectionResult]:
            codes = [round((float(item.pixels[0, 0, 0]) * .229 + .485) * 255) for item in frames]
            batches.append(codes)
            return [PersonDetectionResult(
                np.array([[code, code + 1, code + 2, code + 3]], np.float32) if code else np.empty((0, 4), np.float32),
                np.array([.8], np.float32) if code else np.empty(0, np.float32)) for code in codes]

    class Component(PersonDetectionModule):
        def model_specs(self) -> dict[str, ModelSpec[Detector]]:
            return {"detector": ModelSpec("dino", {}, "fake", "cpu", "float32", {}, Detector)}

    people = make_people_config(tmp_path)
    runtime = replace(people.runtime, dino_detector=replace(people.runtime.dino_detector, short_side=8, max_long_side=16))
    component = Component(replace(people, runtime=runtime))
    settings = {"models": model_identities(component.model_specs(), lambda path: {})}

    errors: list[tuple[str, Exception]] = []

    def run(batch_size: int, *, max_bytes: int = 1024**3, isolate: bool = False) -> dict:
        executions = []
        for clip_id, cameras in videos.items():
            source = ClipSource(clip_id, cameras)
            assembler = PersonDetectionInputAssembler()
            nodes = tuple(ComponentNode(f"person_detection/{video.camera_id}", component, component.io,
                       assembler, {}, AssemblyContext(source, video.camera_id), settings, "test") for video in cameras)
            executions.append(ClipExecution(clip_id, nodes,
                ClipStore(tmp_path / f"{batch_size}-{max_bytes}" / clip_id, json_value(source)), overwrite=True))
        config = BatchConfig(enabled=True, sizes=replace(BatchSizes(), dino=batch_size),
                             max_sources=6, max_working_bytes=max_bytes)
        executor = PlanExecutor(ExecutionPlan(executions), batching=config)
        try:
            recording = tmp_path / f"batch-{batch_size}-{max_bytes}.json"
            with InferenceRecorder(recording):
                executor.run(continue_on_error=isolate, on_clip_error=lambda clip, error: errors.append((clip, error)))
            if batch_size == 3 and not isolate:
                import json
                trace = json.loads(recording.read_text())
                dispatch = trace["batch_dispatches"]["dino"]
                assert dispatch["batches"] == 5 and dispatch["items"] == 12
                assert dispatch["cross_clip_batches"] > 0
                assert dispatch["fill_fraction"] == 12 / 15
                assert dispatch["peak_active_sources"] == 6 and dispatch["peak_queued_items"] == 5
                shared = next(e for e in trace["events"] if e["stage"] == "batch_dispatch"
                              and e["attributes"]["clip_count"] > 1)
                assert {tuple(address) for address in shared["attributes"]["batch_nodes"]} == {
                    ("a", "person_detection/cam0"), ("a", "person_detection/cam1"), ("b", "person_detection/cam0"),
                }
                for clip, node in shared["attributes"]["batch_nodes"]:
                    assert trace["timings"]["by_clip_node"][clip][node]["wall_seconds"] >= (
                        shared["end_ns"] - shared["start_ns"]
                    ) / 1e9
            return {key: json_value(executor.output(key)) for key in executor.plan.references}
        finally:
            assert executor.working_memory.used == 0
            assert executor.working_memory.peak <= max_bytes

    reference = run(1)
    assert all(len(batch) == 1 for batch in batches)
    batches.clear()
    assert run(3) == reference
    assert any(11 in batch and 31 in batch for batch in batches)
    assert any(11 in batch and 21 in batch for batch in batches)
    assert {len(batch) for batch in batches} == {1, 2, 3}
    assert all(not (set(batch) & {51, 61}) or set(batch) <= {51, 61} for batch in batches)
    assert reference[("a", "person_detection/cam0")]["frame_offsets"] == [0, 1, 1, 2]
    assert reference[("a", "person_detection/cam0")]["source_rows"] == [0, 1]
    assert reference[("b", "person_detection/cam0")]["boxes_xyxy"] == [[31., 32., 33., 34.]]
    with pytest.raises(BatchMemoryLimit, match="max_working_bytes"):
        run(3, max_bytes=32)
    assert [(clip, type(error)) for clip, error in errors] == [("a", BatchMemoryLimit)]
    errors.clear()

    def broken_reader(path: Path, **_: Any) -> Iterator[SimpleNamespace]:
        if path.stem == "b-0":
            yield packets[path][0]
            raise VideoReadError("missing next frame")
        yield from packets[path]

    monkeypatch.setattr(person_detection, "OpenCVVideoFrameReader", broken_reader)
    assert run(3, isolate=True) == {key: value for key, value in reference.items() if key[0] != "b"}
    assert [(clip, type(error)) for clip, error in errors] == [("b", VideoReadError)]

    def oom(*_: Any, **__: Any) -> Any:
        batches.append([])
        raise torch.OutOfMemoryError("fake CUDA OOM")

    monkeypatch.setattr(Detector, "predict_prepared_batch", oom)
    batches.clear()
    with pytest.raises(torch.OutOfMemoryError, match="fake CUDA OOM"):
        run(3, isolate=True)
    assert batches == [[]]


def test_court_reads_frame_zero_and_writes_source_camera_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tasks.court_detection.geometry.quality import CourtQuality
    from src.tasks.court_detection.inference import regions
    from src.tennis_scene.pipeline.components.court import court_kp
    from tests.unit.tasks.court_detection.inference.test_unified_predictor import (
        geometry_prediction,
    )
    from tests.unit.tennis_scene.pipeline.config_factories import (
        make_court_kp_config,
        materialize_model_weights,
    )

    sources = {}
    for clip, frames, size in (("a", 41, (30, 20)), ("b", 19, (60, 40))):
        video = SourceVideo("cam0", tmp_path / f"{clip}.mp4", clip, frames, 30., *size)
        sources[clip, "cam0"] = court_kp.CourtDetectionInput(video)
    videos = {inputs.video.path: inputs.video for inputs in sources.values()}
    reads: list[tuple[str, int]] = []
    forwards: list[int] = []
    prediction = geometry_prediction()

    def read(path: Path, frame: int) -> FramePacket:
        video = videos[path]
        reads.append((path.stem, frame))
        return FramePacket(frame, np.full((video.height, video.width, 3), 18, np.uint8), (video.width, video.height))

    class Court:
        adapter = SimpleNamespace(spec=SimpleNamespace(target_bundle=SimpleNamespace(
            targets={"kp": SimpleNamespace(output_channels=14)})))

        def batch_image_size(self, height: int, width: int) -> tuple[int, int]:
            return 32, 48

        def prepare_batch_image(self, rgb: np.ndarray) -> Any:
            return SimpleNamespace(images=torch.zeros(1, 3, *self.batch_image_size(*rgb.shape[:2])))

        def predict_prepared(self, images: list[Any], **kwargs: Any) -> list[Any]:
            forwards.append(len(images))
            return [prediction for _ in images]

    monkeypatch.setattr(court_kp, "read_video_frame", read)
    monkeypatch.setattr(regions, "assess_prediction_quality", lambda *a: CourtQuality(True, .25, (), {}))
    module = materialize_model_weights(court_kp.CourtKPModule(make_court_kp_config(tmp_path)))
    result = _drain(module, Court(), sources, 2)
    assert reads == [("a", 0), ("b", 0)] and forwards == [2]
    for key, item in result.items():
        video = sources[key].video
        assert item.frame_indices.tolist() == [0]
        assert item.diagnostics["source_frame_count"] == video.num_frames
        assert item.diagnostics["cameras"][0]["video_path"] == str(video.path)
        points, _ = prediction.downstream_keypoints()
        np.testing.assert_allclose(item.keypoints[0, 0], points / [video.width - 1, video.height - 1], rtol=1e-6)
        np.testing.assert_array_equal(item.visibility[0, 0], [False] + [True] * 13)


@pytest.mark.parametrize("batching", [False, True], ids=["sequential", "cross-source"])
@pytest.mark.parametrize("fault", ["line", "pose"])
def test_court_publishes_valid_row_when_another_clip_has_nonfinite_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batching: bool, fault: str,
) -> None:
    from src.tasks.base.model_io import bind_model_io
    from src.tasks.court_detection.data.contracts import (
        CourtTargetBundleSpec,
        CourtTargetSpec,
    )
    from src.tasks.court_detection.geometry.quality import CourtQuality
    from src.tasks.court_detection.inference import predictor as court_predictor
    from src.tasks.court_detection.inference import regions
    from src.tasks.court_detection.model_io.adapters import CourtModelIOAdapter
    from src.tasks.court_detection.model_io.contracts import (
        CourtModelOutput,
        CourtModelSpec,
        CourtRawPoseOutput,
    )
    from src.tennis_scene.pipeline.components.court import court_kp
    from src.tennis_scene.pipeline.runtime.model_assets import file_identity
    from src.utils.schema.court import GROUND_COURT_KP_NAMES
    from tests.unit.tasks.court_detection.inference.test_pose_output_predictors import (
        _bundle,
        _loss_config,
        _StaticPoseModel,
    )
    from tests.unit.tasks.court_detection.inference.test_unified_predictor import (
        geometry_prediction,
    )
    from tests.unit.tennis_scene.pipeline.config_factories import (
        make_court_kp_config,
        materialize_model_weights,
    )

    geometry = geometry_prediction()
    assert geometry.keypoint_schema is not None
    targets = dict(_bundle().targets)
    targets["kp"] = CourtTargetSpec("kp", geometry.keypoint_schema, 14, GROUND_COURT_KP_NAMES, torch.float32, False)
    bundle = CourtTargetBundleSpec(targets)
    forwards: list[int] = []

    class Court(_StaticPoseModel):
        def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> CourtModelOutput:
            forwards.append(len(x))
            output = super().forward(x, *args, **kwargs)
            logits = dict(output.dense_logits)
            logits["kp"] = x.new_zeros((len(x), 14, *x.shape[-2:]))
            bad = x[:, 0, 0, 0] < 0
            assert output.pose is not None
            pose = output.pose.values
            if fault == "line":
                logits["line"][bad, 0, 1, 1] = float("nan")
            else:
                pose[bad, 0] = float("nan")
            return CourtModelOutput(logits, CourtRawPoseOutput(pose))

    def read(path: Path, frame: int) -> FramePacket:
        return FramePacket(frame, np.full((20, 30, 3), 20 if path.stem == "bad" else 220, np.uint8), (30, 20))

    monkeypatch.setattr(court_kp, "read_video_frame", read)
    monkeypatch.setattr(court_predictor, "estimate_hybrid_homography", lambda *a, **kw: geometry.homography)
    monkeypatch.setattr(regions, "assess_prediction_quality", lambda *a: CourtQuality(True, .25, (), {}))
    adapter = CourtModelIOAdapter(CourtModelSpec(bundle, 3, 32), loss_config=_loss_config())
    predictor = court_predictor.CourtPredictor(bind_model_io(Court(bundle), adapter), torch.device("cpu"))
    config = make_court_kp_config(tmp_path)
    module = materialize_model_weights(court_kp.CourtKPModule(replace(
        config, region_search=replace(config.region_search, enabled=False))))
    monkeypatch.setattr(module, "_load_predictor", lambda: predictor)
    settings = {"models": model_identities(module.model_specs(), file_identity)}
    name = "court_detection/cam0"
    executions = []
    for clip in ("bad", "good"):
        video = SourceVideo("cam0", tmp_path / f"{clip}.mp4", clip, 1, 30., 30, 20)
        source = ClipSource(clip, (video,))
        context = AssemblyContext(source, "cam0")
        node = ComponentNode(name, module, module.io, CourtDetectionInputAssembler(), {}, context, settings, "test")
        executions.append(ClipExecution(clip, (node,), ClipStore(tmp_path / clip, json_value(source))))
    plan = ExecutionPlan(executions)
    errors: list[tuple[str, Exception]] = []
    executor = PlanExecutor(plan, batching=BatchConfig(enabled=batching))
    executor.run(continue_on_error=True, on_clip_error=lambda clip, error: errors.append((clip, error)))

    assert forwards == ([2] if batching else [1, 1])
    assert len(errors) == 1 and errors[0][0] == "bad"
    message = "line logits" if fault == "line" else "Raw Court pose"
    assert isinstance(errors[0][1], ValueError) and message in str(errors[0][1])
    assert plan.statuses == {("bad", name): "failed", ("good", name): "executed"}
    assert plan.clips["bad"].store.active(name) is None
    assert plan.clips["good"].store.active(name) == plan.references[("good", name)]
    good = executor.output(("good", name))
    assert good.frame_indices.tolist() == [0]
    np.testing.assert_allclose(good.keypoints[0, 0, 1], [15 / 29, 3 / 19], rtol=1e-6)


def test_pose_and_clip_keep_sparse_rows_and_invalid_crop_masks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    a = feature_inputs(tmp_path)
    boxes = a.detections.boxes_xyxy + np.array([12, 0, 12, 0], np.float32)
    # A positive-area box outside the image remains a pose row and has no CLIP embedding.
    boxes[2] = [66, 4, 78, 34]
    b = replace(a, video=replace(a.video, path=tmp_path / "b.mp4"),
                detections=replace(a.detections, boxes_xyxy=boxes))
    empty = replace(a, detections=PersonDetectionOutput(
        a.video.camera_id, np.zeros(6, np.int64), np.empty((0, 4), np.float32),
        np.empty(0, np.float32), np.empty(0, np.int64)))
    sources = {("a", "cam"): a, ("b", "cam"): b, ("empty", "cam"): empty}
    decoders = {a.video.path: OpenCVDecodeIdentity("FFMPEG", {"threads": 1.}, {}),
                b.video.path: OpenCVDecodeIdentity("FFMPEG", {"threads": 2.}, {})}
    reads: Counter[tuple[Path, bool]] = Counter()

    def reader(path: Path, *, max_frames: int, expected_decoder: OpenCVDecodeIdentity | None) -> Iterator[SimpleNamespace]:
        if expected_decoder is not None:
            assert expected_decoder == decoders[path]
        reads[path, expected_decoder is not None] += 1
        for frame in range(max_frames):
            image: np.ndarray = np.full((48, 64, 3), 30 + frame + 60 * (path == b.video.path), np.uint8)
            yield SimpleNamespace(index=frame, frame=image)

    monkeypatch.setattr(person_features, "OpenCVVideoFrameReader", reader)
    pose_batches: list[int] = []
    clip_batches: list[int] = []

    class Pose:
        def submit_crops(self, pixels: torch.Tensor, boxes: torch.Tensor) -> Any:
            pose_batches.append(len(pixels))
            result = SimpleNamespace(keypoints=boxes[:, None].expand(-1, 17, -1).clone())
            return SimpleNamespace(decode=lambda: result, wait=lambda: None, close=lambda: None)

    class Encoder:
        name = person_features.CLIP_ENCODER
        input_size = (8, 4)

        def submit(self, pixels: torch.Tensor) -> Any:
            clip_batches.append(len(pixels))
            embeddings = torch.zeros((len(pixels), 1280))
            embeddings[:, 0] = pixels[:, 0, 0, 0]
            embeddings[:, 1] = 1.
            result = torch.nn.functional.normalize(embeddings, dim=1)
            return SimpleNamespace(decode=lambda: result, wait=lambda: None, close=lambda: None)

    pose_module = person_features.PersonPoseFeaturesModule(make_people_config(tmp_path))
    appearance = person_features.PersonAppearanceFeaturesModule(fake_encoder_spec(Encoder), capture_frame_sha256=True)
    apps = {key: person_features.PersonAppearanceFeaturesInput(value.video, value.detections, decoders[value.video.path])
            for key, value in sources.items()}
    poses = _drain(pose_module, Pose(), sources, 1)
    embeddings = _drain(appearance, Encoder(), apps, 1)
    pose_batches.clear()
    clip_batches.clear()
    more_poses = _drain(pose_module, Pose(), sources, 4)
    more_embeddings = _drain(appearance, Encoder(), apps, 4)
    for key in sources:
        assert json_value(more_poses[key]) == json_value(poses[key])
        assert json_value(more_embeddings[key]) == json_value(embeddings[key])
    assert pose_batches == [4, 4] and clip_batches == [4, 3]
    assert reads == {(source.video.path, bound): 2 for source in (a, b) for bound in (False, True)}
    assert poses[("a", "cam")].source_rows.tolist() == [3, 8, 11, 19]
    assert poses[("a", "cam")].keypoints[0, 0, 0] == 10
    assert poses[("b", "cam")].keypoints[0, 0, 0] == 22
    assert embeddings[("b", "cam")].appearance_valid.tolist() == [True, True, False, True]
    assert not embeddings[("b", "cam")].embeddings[2].any()
    for clip_id, first_pixel in (("a", 30), ("b", 90)):
        expected = [sha256(bytes([first_pixel + frame]) * (48 * 64 * 3)).digest() if frame in (0, 2, 3)
                    else bytes(32) for frame in range(5)]
        assert [row.tobytes() for row in more_embeddings[(clip_id, "cam")].frame_sha256] == expected
    assert not more_embeddings[("empty", "cam")].frame_sha256.any()


def test_real_udp_decoder_preserves_each_clip_with_missing_joints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = feature_inputs(tmp_path)
    assert request.detections.source_rows is not None
    one_detection = replace(request.detections, frame_offsets=np.array([0, 1], np.int64),
                            boxes_xyxy=request.detections.boxes_xyxy[:1], confidence=request.detections.confidence[:1],
                            source_rows=request.detections.source_rows[:1])
    dark = replace(request, video=replace(request.video, num_frames=1), detections=one_detection)
    light = replace(dark, video=replace(dark.video, path=tmp_path / "light.mp4"),
                    detections=replace(one_detection,
                                       boxes_xyxy=one_detection.boxes_xyxy + np.array([10, 0, 10, 0], np.float32)))
    sources = {("dark", "cam"): dark, ("light", "cam"): light}
    forwards: list[int] = []

    class Heatmaps(torch.nn.Module):
        def forward(self, images: torch.Tensor) -> torch.Tensor:
            forwards.append(len(images))
            maps = images.new_zeros((len(images), 17, 64, 48))
            # The first joint stays absent. The next clip changes the last
            # plane that an invalid first-joint index used to wrap into.
            maps[:, 5, 31, 23] = .8
            maps[images[:, 0, 128, 96] > 0, 16] = .9
            return maps

    def reader(path: Path, **_: Any) -> Iterator[FramePacket]:
        frame: np.ndarray = np.full((48, 64, 3), 235 if path == light.video.path else 10, np.uint8)
        yield FramePacket(0, frame, (64, 48))

    monkeypatch.setattr(person_features, "OpenCVVideoFrameReader", reader)
    people = make_people_config(tmp_path)
    pose = person_features.ViTPosePose2D(people.vitpose_checkpoint, device="cpu", flip_test=False,
                                         batch_size=2, head_config=people.runtime.vitpose.head)
    pose._pose, pose._loaded = Heatmaps(), True
    component = person_features.PersonPoseFeaturesModule(people)
    separate = _drain(component, pose, sources, 1)
    mixed = _drain(component, pose, sources, 2)

    assert forwards == [1, 1, 2]
    assert mixed[("dark", "cam")].keypoints[0, 16, 2] == 0
    assert mixed[("light", "cam")].keypoints[0, 16, 2] == np.float32(.9)
    for key in sources:
        np.testing.assert_array_equal(mixed[key].keypoints, separate[key].keypoints)
        assert mixed[key].keypoints[0, 0, 2] == 0
        assert mixed[key].keypoints[0, 5, 2] == np.float32(.8)


def test_hmr2_does_one_read_per_camera_and_scatters_segments_per_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = {("clip-a", "hmr2"): asymmetric_selection(tmp_path),
               ("clip-b", "hmr2"): asymmetric_selection(tmp_path, "clip-b")}
    reads: Counter[Path] = Counter()
    forward: list[int] = []

    def reader(path: Path, *, max_frames: int) -> Iterator[SimpleNamespace]:
        reads[path] += 1
        for i in range(max_frames):
            code = 17 + i + 35 * (path.stem == "cam1") + 80 * (path.parent.name == "clip-b")
            yield SimpleNamespace(index=i, frame=np.full((480, 640, 3), code, np.uint8))

    class HMR:
        def predict_crops(self, pixels: torch.Tensor) -> Any:
            forward.append(len(pixels))
            return SimpleNamespace(features=pixels[:, 0, 128, 128, None].expand(-1, 1024))

    monkeypatch.setattr(hmr2_features, "OpenCVVideoFrameReader", reader)
    module = HMR2FeaturesModule(make_people_config(tmp_path))
    baseline = _drain(module, HMR(), sources, 1)
    forward.clear()
    reads.clear()
    batched = _drain(module, HMR(), sources, 4)
    assert forward == [4, 4, 4, 4, 2]
    assert len(reads) == 4 and set(reads.values()) == {1}
    for key, clip in batched.items():
        assert json_value(clip) == json_value(baseline[key])
        assert clip.clip_id == key[0]
        body = clip.bodies[0]
        assert (body.person_id, body.camera_id, body.video_sha256) == (9, "cam1", f"{key[0]}-cam1-sha")
        assert body.segments[1].source_frames.tolist() == [10, 14]
        red = (17 + 35 + 10 + 80 * (key[0] == "clip-b")) / 255.
        assert body.segments[1].features[0, 0] == pytest.approx((red - .485) / .229)


@pytest.mark.parametrize("aggregation", ["last_window_wins", "max_score", "nearest_window_centre_then_earlier_start"])
def test_ball_batches_only_the_window_axis_and_keeps_selected_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aggregation: str,
) -> None:
    codes = {"a0": [11, 12, 13, 14, 15, 16], "a1": [21, 22, 23, 24, 25], "b0": [31, 32, 33]}
    addresses = {"a0": ("a", "cam0"), "a1": ("a", "cam1"), "b0": ("b", "cam0")}
    sources = {addresses[key]: BallDetectionInput(
        SourceVideo(addresses[key][1], tmp_path / f"{key}.mp4", key, len(frames), 30., 6, 4))
        for key, frames in codes.items()}

    def reader(path: Path, *, max_frames: int) -> Iterator[FramePacket]:
        for index, code in enumerate(codes[path.stem][:max_frames]):
            yield FramePacket(index, np.full((4, 6, 3), code, np.uint8), (6, 4))

    seen: list[list[list[int]]] = []

    class Ball:
        configured_frames = 3

        def predict(self, pixels: torch.Tensor, *, candidate_config: BallCandidateConfig) -> BallPrediction:
            actual = (pixels[:, :, 0, 0, 0] * 255).round().to(torch.int64).tolist()
            seen.append(actual)
            maps = torch.full((len(pixels), 3, 4, 6), .01)
            for b, window in enumerate(actual):
                for t, value in enumerate(window):
                    maps[b, t, 1, value % 5] = .5 + t / 10
            return _prediction(maps, candidate_config)

    monkeypatch.setattr(ball_detection, "OpenCVVideoFrameReader", reader)
    config = replace(make_ball_config(tmp_path), num_frames=3, image_size=(4, 6), window_stride=2,
                     overlap_aggregation=aggregation)
    module = BallDetectionModule(config)
    base = _drain(module, Ball(), sources, 1)
    seen.clear()
    outputs = _drain(module, Ball(), sources, 4)
    assert json_value([outputs[key] for key in sources]) == json_value([base[key] for key in sources])
    assert seen == [[[11, 12, 13], [21, 22, 23], [31, 32, 33], [13, 14, 15]], [[23, 24, 25], [14, 15, 16]]]
    expected = {
        "last_window_wins": [0, 0, 2, 3, 3, 3],
        "max_score": [0, 0, 0, 2, 2, 3],
        "nearest_window_centre_then_earlier_start": [0, 0, 0, 2, 3, 3],
    }[aggregation]
    assert outputs[("a", "cam0")].evidence.selected_window_start.tolist() == expected
    assert outputs[("b", "cam0")].evidence.selected_time_index.tolist() == [0, 1, 2]


def test_real_x3d_batch_and_tail_each_report_one_forward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tennis_scene.pipeline.orchestration.video_batch import VideoBatchProgress

    def reader(path: Path, *, max_frames: int) -> Iterator[FramePacket]:
        start = 30 if path.stem == "a" else 150
        for index in range(max_frames):
            yield FramePacket(index, np.full((24, 40, 3), start + index, np.uint8), (40, 24))

    monkeypatch.setattr(ball_detection, "OpenCVVideoFrameReader", reader)
    image_size = (24, 40)
    # Keep the production T32 window and aggregation. Run the real CPU model
    # on a small spatial grid by substituting the size at the resize boundary.
    monkeypatch.setattr(ball_detection, "BgrToRgbUint8Transform",
                        lambda **_: BgrToRgbUint8Transform(image_size=image_size))
    config = make_x3d_ball_config(tmp_path)
    sources = {(clip, "cam0"): BallDetectionInput(
        SourceVideo("cam0", tmp_path / f"{clip}.mp4", clip, frames, 30., 40, 24))
        for clip, frames in (("a", 48), ("b", 32))}
    progress = VideoBatchProgress(tmp_path / "progress", "video_000", "fixture: x3d\n",
        overwrite=False, continue_on_error=True, recording_devices=(),
        batching=BatchConfig(enabled=True, sizes=BatchSizes(ball=2)), recording_sample_interval=.5,
        synchronize_cuda=False, record_preflight_failure=True)
    progress.bind_inputs("fixture", ())
    model_config = replace(small_model("dpt", frames=config.num_frames),
                           encoder_variant="x3d_csn", temporal_mixing="depthwise3d")
    predictor = X3DDPTPredictor(MDDDPTDetector(model_config), device=torch.device("cpu"), image_size=image_size,
                                precision=config.precision, subpixel_refine=config.subpixel_refine,
                                compile_mode=config.compile_mode)
    with progress.recorder:
        outputs = _drain(BallDetectionModule(config), predictor, sources, 2)
    progress.flush()

    events = progress.recorder.events
    dispatches = [event["attributes"] for event in events if event["stage"] == "batch_dispatch"]
    assert [(attrs["batch_items"], attrs["clip_count"]) for attrs in dispatches] == [(2, 2), (1, 1)]
    forward = [event for event in events if event["stage"] == "inference"]
    assert [event["attributes"]["batch_shape"] for event in forward] == [[2, 32, 3, 24, 40], [1, 32, 3, 24, 40]]
    assert all(event["status"] == "ok" and event["attributes"]["device"] == "cpu" for event in forward)
    assert sum(event["stage"] == "transfer" and event["attributes"].get("model") == "Ball" for event in events) == 2
    assert progress.document["batch_shapes"] == {"Ball": {
        "[2, 32, 3, 24, 40]": {"succeeded": 1, "failed": 0, "items": 2},
        "[1, 32, 3, 24, 40]": {"succeeded": 1, "failed": 0, "items": 1},
    }}
    assert outputs[("a", "cam0")].evidence.selected_window_start.tolist() == [0] * 24 + [16] * 24
    assert outputs[("b", "cam0")].evidence.selected_window_start.tolist() == [0] * 32


@pytest.mark.parametrize("limit_mib", [500, 1500])
def test_x3d_rejects_budget_before_production_size_forward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit_mib: int,
) -> None:
    config = replace(make_x3d_ball_config(tmp_path), pin_memory=True)
    module = BallDetectionModule(config)
    frame = torch.zeros(3, 1, 1, dtype=torch.uint8).expand(3, 720, 1280)
    video = SourceVideo("cam0", tmp_path / "video.mp4", "media", 32, 30., 1920, 1080)

    def windows(source: SourceVideo, length: int) -> Iterator[TemporalWindow[torch.Tensor]]:
        assert (source, length) == (video, 32)
        yield TemporalWindow(0, tuple(range(length)), (frame,) * length)

    class UncalledPredictor:
        @property
        def configured_frames(self) -> int:
            raise AssertionError("The X3D predictor was reached before checking the working memory limit")

    monkeypatch.setattr(module, "_windows", windows)
    limit = limit_mib * 1024**2
    with pytest.raises(BatchMemoryLimit, match=f"max_working_bytes={limit:,}"):
        _drain(module, UncalledPredictor(), {("a", "cam0"): BallDetectionInput(video)}, 1,
               max_bytes=limit)
