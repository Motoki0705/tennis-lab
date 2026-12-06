from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.evaluation import __main__ as cli
from src.tasks.event_vlm.evaluation.inference import (
    CompletedPrompt,
    Completion,
    Prompt,
    candidate_seed,
)
from src.tasks.event_vlm.evaluation.scoring import (
    AnswerFormat,
    GenerationSettings,
    read_raw,
    score,
)
from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    FrameClock,
    GroundTruth,
    Source,
    TargetView,
    UpstreamPeak,
    Window,
    WindowView,
)
from src.tasks.event_vlm.sft import INPUT_PINS, V4_VERSION, VERSION
from src.tasks.event_vlm.sft.chat import Example, make_example
from src.tasks.event_vlm.sft.release import SCHEMA, Release
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS, MODEL_SPECS
from src.tasks.event_vlm.web_events import SPLIT_USES


def _example(root: Path, source: Source) -> Example:
    upstream = source == "upstream_pred"
    cameras = ("cam0", "cam3") if upstream else ("cam0",)
    clock = FrameClock(time_base=(1, 20), first_pts=0, pts_step=1)
    source_views = []
    for camera in cameras:
        relative = f"media/{camera}.mp4"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(camera.encode())
        asset = Asset(path=relative, sha256=sha256_file(path))
        source_views.append(
            WindowView(
                camera_id=camera,
                source=asset,
                video=asset,
                source_clock=clock,
                window_clock=clock,
                size=(80, 48),
            )
        )
    candidate = Candidate(
        clip_id=source,
        candidate_id=f"candidate/{source}",
        split="val",
        source=source,
        original_frame=10,
        original_fps=(20, 1),
        camera_views=tuple(
            TargetView(camera_id=cam, pts=10, time_base=(1, 20)) for cam in cameras
        ),
        ground_truth=GroundTruth(
            event_id="contact",
            original_frame=10,
            kind="bounce",
            subtype="bounce",
            annotation_status="certain",
        ),
        upstream=UpstreamPeak(kind="shot", score=0.6) if upstream else None,
        match="misclassified" if upstream else None,
        score_clip_outcome="fp" if upstream else None,
        annotation_coverage=True,
    )
    window = Window(
        candidate_id=candidate.candidate_id,
        clip_id=candidate.clip_id,
        split="val",
        original_fps=candidate.original_fps,
        clip_frames=31,
        source_start=0,
        source_stop=31,
        target_frame=10,
        camera_views=tuple(source_views),
    )
    return make_example(candidate, window)


@pytest.fixture
def release(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / VERSION
    rows = [
        _example(tmp_path / V4_VERSION, "upstream_pred"),
        _example(root / "val/web", "web_annotation"),
    ]
    path = root / "val/examples.jsonl"
    path.write_text(
        "".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8"
    )
    (root / "test").mkdir()
    (root / "test/heldout.mp4").write_bytes(b"must not be exported")
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA,
                "version": VERSION,
                "inputs": INPUT_PINS,
                "partitions": {
                    "val": {
                        "use": SPLIT_USES["val"],
                        "examples": {
                            "path": "val/examples.jsonl",
                            "sha256": sha256_file(path),
                        },
                    },
                    "test": {"use": SPLIT_USES["test"], "private": "heldout.mp4"},
                },
            }
        ),
        encoding="utf-8",
    )
    return root, sha256_file(manifest)


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    spec = MODEL_SPECS["M2"]
    snapshot = (
        tmp_path
        / "hf"
        / ("models--" + spec.repo_id.replace("/", "--"))
        / "snapshots"
        / spec.revision
    )
    snapshot.mkdir(parents=True)
    config = '{"model_type":"qwen3_5"}'
    (snapshot / "config.json").write_text(config, encoding="utf-8")
    weights = tmp_path / "trained"
    weights.mkdir()
    (weights / "config.json").write_text(config, encoding="utf-8")
    (weights / "merged_checkpoint.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "base_model": spec.repo_id,
                "base_revision": spec.revision,
                "checkpoint_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    (weights / "model.safetensors").write_bytes(b"original model weights")
    return weights


def _args(dataset: Path, sha: str, output: Path, *, model: str = "M2") -> list[str]:
    return [
        "run",
        "--dataset",
        str(dataset),
        "--sha256",
        sha,
        "--model",
        model,
        "--cache",
        str(output.parent / "hf"),
        "--output",
        str(output),
    ]


def test_cli_rejects_test_before_opening_the_release(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "output"
    with pytest.raises(SystemExit) as error:
        cli.main([*_args(tmp_path / "absent", "a" * 64, output), "--split", "test"])
    assert error.value.code == 2
    assert "invalid choice: 'test'" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    ("model", "answer_format"),
    (("M2", "tool_call"), ("M4", "free"), ("M4", "tool_call"), ("M5", "free")),
)
def test_cli_rejects_transformers_thinking_before_opening_the_release(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    model: str,
    answer_format: AnswerFormat,
) -> None:
    output = tmp_path / "output"
    args = _args(tmp_path / "absent", "a" * 64, output, model=model)
    with pytest.raises(SystemExit) as error:
        cli.main(
            [
                *args,
                "--engine",
                "transformers",
                "--enable-thinking",
                "--answer-format",
                answer_format,
            ]
        )
    assert error.value.code == 2
    assert (
        "--enable-thinking requires vLLM for candidate-specific seeds"
        in capsys.readouterr().err
    )
    assert not output.exists()


@pytest.mark.parametrize(
    ("model", "thinking", "context", "concurrency", "batched_tokens", "tool_prefix"),
    [
        ("M2", True, 73728, 8, 8192, "\n\n"),
        ("M4", False, 8192, 8, 16384, None),
        ("M4", True, 73728, 32, 8192, "\n\n"),
        ("M5", True, 69632, 1, None, ""),
    ],
    ids=["m2-thinking", "m4-nonthinking", "m4-thinking", "m5-thinking"],
)
def test_cli_selects_pinned_tool_run_defaults(
    tmp_path: Path,
    release: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    thinking: bool,
    context: int,
    concurrency: int,
    batched_tokens: int | None,
    tool_prefix: str | None,
) -> None:
    dataset, sha = release
    output = tmp_path / "output"
    spec = EVALUATION_MODEL_SPECS[model]
    snapshot = (
        tmp_path
        / "hf"
        / ("models--" + spec.repo_id.replace("/", "--"))
        / "snapshots"
        / spec.revision
    )
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    if model != "M2":
        (snapshot / "generation_config.json").write_text(
            json.dumps(
                {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20}
            ),
            encoding="utf-8",
        )

    class BackendReached(Exception):
        pass

    def backend(
        selected_model: str,
        cache: Path,
        checkpoint: Path | None,
        generation: GenerationSettings,
        **options: object,
    ) -> None:
        assert selected_model == model
        assert (generation.max_new_tokens, generation.max_length, generation.seed) == (
            65536 if thinking else 1024,
            context,
            0 if thinking else None,
        )
        assert (options["concurrency"], options["max_num_batched_tokens"]) == (
            concurrency,
            batched_tokens,
        )
        assert options["mtp_tokens"] is None
        raise BackendReached

    monkeypatch.setattr(cli, "model_files_sha256", lambda *_: "a" * 64)
    monkeypatch.setattr(cli, "GpuMemory", nullcontext)
    monkeypatch.setattr(cli, "VllmBackend", backend)
    args = [*_args(dataset, sha, output, model=model), "--answer-format", "tool_call"]
    if thinking:
        args.append("--enable-thinking")
    with pytest.raises(BackendReached):
        cli.main(args)
    request_path = output / "run_request.json"
    request = json.loads(request_path.read_text())
    assert (request["batch_size"], request["max_num_batched_tokens"]) == (
        concurrency,
        batched_tokens,
    )
    if model == "M2":
        assert request["generation"]["sampling_source"].endswith(
            f"/{spec.revision}/README.md"
        )
        assert request["generation"]["sampling"]["presence_penalty"] == 1.5
    if thinking:
        assert request.pop("tool_call_answer_prefix") == tool_prefix
        request_path.write_text(json.dumps(request), encoding="utf-8")
        with pytest.raises(ValueError, match="saved evaluation settings differ"):
            cli.main([*args, "--resume"])
    else:
        assert "tool_call_answer_prefix" not in request


@pytest.mark.parametrize("engine", ["transformers", "vllm"])
def test_cli_requires_merged_weights_for_a_peft_adapter(
    tmp_path: Path, release: tuple[Path, str], checkpoint: Path, engine: str
) -> None:
    dataset, sha = release
    (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
    output = tmp_path / "output"
    with pytest.raises(
        ValueError, match="Merge the PEFT adapter into full Hugging Face weights"
    ):
        cli.main(
            [
                *_args(dataset, sha, output),
                "--engine",
                engine,
                "--checkpoint",
                str(checkpoint),
            ]
        )
    assert not output.exists()


def test_cli_rejects_merged_checkpoint_from_another_model(
    tmp_path: Path, release: tuple[Path, str], checkpoint: Path
) -> None:
    dataset, sha = release
    other = MODEL_SPECS["M4"]
    (checkpoint / "merged_checkpoint.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "base_model": other.repo_id,
                "base_revision": other.revision,
                "checkpoint_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="base model or revision differs"):
        cli.main(
            [
                *_args(dataset, sha, output, model="M2"),
                "--engine",
                "vllm",
                "--checkpoint",
                str(checkpoint),
            ]
        )
    assert not output.exists()


@pytest.mark.parametrize("changed", ("model", "engram"))
def test_m5_resume_checks_shard_contents_under_the_same_hub_links(
    tmp_path: Path,
    release: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
    changed: str,
) -> None:
    dataset, sha = release
    spec = EVALUATION_MODEL_SPECS["M5"]
    repository = tmp_path / "hf" / ("models--" + spec.repo_id.replace("/", "--"))
    snapshot = repository / "snapshots" / spec.revision
    snapshot.mkdir(parents=True)
    blobs = repository / "blobs"
    blobs.mkdir()
    (snapshot / "config.json").write_text(
        '{"model_type":"qwen4_moe"}', encoding="utf-8"
    )
    shards = {
        "model": "model.language_model.layers.0.self_attn.q_proj.weight",
        "engram": "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
    }
    weight_map = {}
    blob_by_kind = {}
    for index, (kind, tensor) in enumerate(shards.items(), 1):
        filename = f"model-{index:05d}-of-00002.safetensors"
        weight_map[tensor] = filename
        original = kind.encode()
        blob = blobs / sha256(original).hexdigest()
        blob.write_bytes(original)
        (snapshot / filename).symlink_to(blob)
        blob_by_kind[kind] = blob
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )

    started: list[str] = []

    def interrupt(model: str, *_args: object, **_kwargs: object) -> None:
        started.append(model)
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(cli, "GpuMemory", nullcontext)
    monkeypatch.setattr(cli, "VllmBackend", interrupt)
    output = tmp_path / "output"
    flags = _args(dataset, sha, output, model="M5")
    with pytest.raises(RuntimeError, match="simulated interruption"):
        cli.main(flags)
    run_request = (output / "run_request.json").read_bytes()
    assert len(json.loads(run_request)["model_files_sha256"]) == 64
    with pytest.raises(RuntimeError, match="simulated interruption"):
        cli.main([*flags, "--resume"])

    blob_by_kind[changed].write_bytes(changed.swapcase().encode())
    with pytest.raises(
        ValueError, match="saved model file identity is missing or differs"
    ):
        cli.main([*flags, "--resume"])
    assert started == ["M5", "M5"]
    assert (output / "run_request.json").read_bytes() == run_request


@pytest.fixture
def interrupted_m5(
    tmp_path: Path, release: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, list[str], dict[str, Any], list[str]]:
    dataset, sha = release
    output = tmp_path / "m5"
    runtime = {
        "vllm": "qwen4-build",
        "xgrammar": "0.2.9",
        "sampling_params": {
            "temperature": 1.0,
            "structured_outputs": {"structural_tag": "submit_contact"},
        },
        "structured_outputs_config": {"backend": "xgrammar"},
        "request_seed": "candidate-specific SHA-256",
        "eos_token_ids": [248044, 248046],
        "thinking_end_token_id": 248069,
        "kv_cache_budget": {"capacity_tokens": 234685, "required_tokens": 208896},
    }
    completed: list[str] = []

    class FakeBackend:
        def __init__(self, *_: object, **__: object):
            self.runtime = runtime

        def generate(self, prompts: Iterable[Prompt]) -> Iterator[CompletedPrompt]:
            request = json.loads((output / "run_request.json").read_bytes())
            assert request["runtime_identity"]["batch_size"] == 3
            assert request["runtime_identity"]["max_length"] == 69632
            answer = (
                "<tool_call>\n<function=submit_contact>\n"
                "<parameter=status>\nresolved\n</parameter>\n"
                "<parameter=kind>\nbounce\n</parameter>\n"
                "<parameter=subtype>\nbounce\n</parameter>\n</function>\n</tool_call>"
            )
            for prompt in prompts:
                completed.append(prompt.candidate_id)
                yield CompletedPrompt(
                    prompt,
                    Completion(
                        f"Reasoning.</think>{answer}",
                        100,
                        60,
                        40,
                        "stop",
                        thinking_text="Reasoning.",
                        final_answer=answer,
                        thinking_tokens=2,
                        thinking_end_token_id=248069,
                        stop_token_id=248046,
                    ),
                    0.0,
                    1.0,
                    3,
                    request_seed=candidate_seed(0, prompt.candidate_id),
                )
                if len(completed) == 1:
                    raise RuntimeError("Interrupted after one prediction")

    spec = EVALUATION_MODEL_SPECS["M5"]
    snapshot = (
        tmp_path
        / "hf"
        / ("models--" + spec.repo_id.replace("/", "--"))
        / "snapshots"
        / spec.revision
    )
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "generation_config.json").write_text(
        '{"do_sample":true,"temperature":1.0,"top_p":0.95,"top_k":20}', encoding="utf-8"
    )
    monkeypatch.setattr(cli, "model_files_sha256", lambda *_: "a" * 64)
    monkeypatch.setattr(cli, "VllmBackend", FakeBackend)
    monkeypatch.setattr(
        cli,
        "GpuMemory",
        lambda: nullcontext(
            SimpleNamespace(sample_timeouts=0, observed_peak=lambda: (100, None))
        ),
    )
    flags = [
        *_args(dataset, sha, output, model="M5"),
        "--enable-thinking",
        "--answer-format",
        "tool_call",
        "--batch-size",
        "3",
    ]
    with pytest.raises(RuntimeError, match="Interrupted after one prediction"):
        cli.main(flags)
    return output, flags, runtime, completed


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("vllm", "other-qwen4-build"),
        ("xgrammar", "0.2.10"),
        ("eos_token_ids", [248046]),
        ("thinking_end_token_id", 248070),
        ("sampling_params", {"temperature": 0.75}),
        ("structured_outputs_config", {"backend": "outlines"}),
        ("candidate_seeds_sha256", None),
    ),
)
def test_m5_resume_rejects_changed_runtime_before_changing_artifacts(
    interrupted_m5: tuple[Path, list[str], dict[str, Any], list[str]],
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: Any,
) -> None:
    output, flags, runtime, completed = interrupted_m5
    with (output / "raw.jsonl").open("ab") as handle:
        handle.write(b'{"candidate_id":')
    names = ("run_request.json", "run.json", "raw.jsonl")
    original = {name: (output / name).read_bytes() for name in names}
    if field == "candidate_seeds_sha256":
        monkeypatch.setattr(
            "src.tasks.event_vlm.evaluation.resume.candidate_seed",
            lambda seed, candidate: candidate_seed(seed + 1, candidate),
        )
    else:
        runtime[field] = value
    with pytest.raises(ValueError, match="saved generation runtime differs"):
        cli.main([*flags, "--resume"])
    assert {name: (output / name).read_bytes() for name in names} == original
    assert len(completed) == 1


@pytest.mark.parametrize(
    "evidence", ["request-only", "legacy-run", "incomplete", "different-saved-run"]
)
def test_m5_resume_uses_saved_runtime_evidence(
    interrupted_m5: tuple[Path, list[str], dict[str, Any], list[str]],
    evidence: str,
) -> None:
    output, flags, _, completed = interrupted_m5
    request_path, run_path = output / "run_request.json", output / "run.json"
    request, run = (
        json.loads(request_path.read_bytes()),
        json.loads(run_path.read_bytes()),
    )
    assert request["runtime_identity"] == run["runtime_identity"]
    assert run["runtime"]["kv_cache_budget"] == {
        "capacity_tokens": 234685,
        "required_tokens": 208896,
    }
    assert len(request["runtime_identity"]["structured_outputs_sha256"]) == 64
    if evidence in {"legacy-run", "incomplete"}:
        del request["runtime_identity"]
        del run["runtime_identity"]
        request_path.write_text(json.dumps(request))
        run_path.write_text(json.dumps(run))
    if evidence in {"request-only", "incomplete"}:
        run_path.unlink()
    if evidence == "different-saved-run":
        run["runtime"]["xgrammar"] = "different-from-request"
        run_path.write_text(json.dumps(run))
    if evidence in {"incomplete", "different-saved-run"}:
        before = {file.name: file.read_bytes() for file in output.iterdir()}
        with pytest.raises(ValueError, match="saved .*generation runtime"):
            cli.main([*flags, "--resume"])
        assert {file.name: file.read_bytes() for file in output.iterdir()} == before
        assert len(completed) == 1
    else:
        cli.main([*flags, "--resume"])
        prediction_file = output / "raw.jsonl"
        result = json.loads(run_path.read_bytes())
        assert len(read_raw(prediction_file)) == len(set(completed)) == 2
        assert result["resumed_predictions"] == 1
        assert (
            result["runtime_identity"]
            == json.loads(request_path.read_bytes())["runtime_identity"]
        )


def test_val_export_preserves_pins_and_copies_only_referenced_val_assets(
    tmp_path: Path, release: tuple[Path, str], capsys: pytest.CaptureFixture[str]
) -> None:
    dataset, sha = release
    archive = tmp_path / "val.tar"
    cli.main(
        [
            "pack-val",
            "--data-root",
            str(dataset.parent),
            "--release-sha256",
            sha,
            "--archive",
            str(archive),
        ]
    )
    pins = json.loads(capsys.readouterr().out)
    unpacked = tmp_path / "unpacked"
    unpack = [
        "unpack-val",
        "--archive",
        str(archive),
        "--destination",
        str(unpacked),
        "--manifest-sha256",
        pins["val_manifest_sha256"],
    ]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        cli.main([*unpack, "--archive-sha256", "0" * 64])
    assert not unpacked.exists()
    cli.main([*unpack, "--archive-sha256", pins["archive_sha256"]])
    val = Release.load(unpacked / VERSION, unpacked, pins["val_manifest_sha256"])
    assert val.manifest["partitions"].keys() == {"val"}
    assert val.manifest["source_manifest_sha256"] == sha
    assert len(val.evaluation("val")) == 2
    assert {
        p.relative_to(unpacked).as_posix() for p in unpacked.rglob("*") if p.is_file()
    } == {
        f"{VERSION}/manifest.json",
        f"{VERSION}/val/examples.jsonl",
        f"{VERSION}/val/web/media/cam0.mp4",
        f"{V4_VERSION}/media/cam0.mp4",
        f"{V4_VERSION}/media/cam3.mp4",
    }


@pytest.mark.parametrize("answer_format", ("free", "clarified", "tool_call"))
def test_cli_preserves_raw_text_for_rescoring_and_comparison(
    tmp_path: Path,
    release: tuple[Path, str],
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer_format: AnswerFormat,
) -> None:
    dataset, sha = release
    malformed = "\n I saw a bounce.\n"
    correct = '{"status":"resolved","kind":"bounce","subtype":"bounce"}'
    if answer_format == "tool_call":
        correct = (
            "<tool_call>\n<function=submit_contact>\n"
            "<parameter=status>\nresolved\n</parameter>\n"
            "<parameter=kind>\nbounce\n</parameter>\n"
            "<parameter=subtype>\nbounce\n</parameter>\n</function>\n</tool_call>"
        )
    output = tmp_path / "predictions"
    raw = output / "raw.jsonl"

    class FakeBackend:
        runtime: dict[str, Any] = {"vllm": "0.34.0", "eos_token_ids": [248046]}
        if answer_format == "tool_call":
            runtime.update(
                sampling_params={"structured_outputs": {"structural_tag": "contact"}},
                structured_outputs_config={"backend": "xgrammar"},
            )

        def __init__(
            self, *_: object, concurrency: int, views: int, **_options: object
        ):
            assert (concurrency, views) == (2, 1)

        def generate(self, prompts: Iterable[Prompt]) -> Iterator[CompletedPrompt]:
            meiji, *remaining = prompts
            assert meiji.media_root == tmp_path / V4_VERSION
            expected_end = "The upstream detector proposed shot."
            if answer_format == "clarified":
                expected_end += " Output exactly one JSON object with the keys status, kind, and subtype. Output only the object."
            assert meiji.chat.question.endswith(expected_end)
            assert meiji.chat.plan.settings.camera_ids == ("cam3",)
            assert meiji.chat.plan.source_frames == (0, 2, 4, 6, 8, 10, 12, 14)
            assert meiji.chat.assistant_text is None
            if remaining:
                (web,) = remaining
                assert web.media_root == dataset / "val/web"
                assert "upstream detector" not in web.chat.question
                assert web.chat.plan.settings.size == (120, 80)
                assert web.chat.assistant_text is None
                yield CompletedPrompt(
                    web,
                    Completion(correct, 42, 25, 20, "stop", stop_token_id=248046),
                    0.5,
                    1.5,
                    2,
                )
                assert [row.text for row in read_raw(raw)] == [correct]
                raise RuntimeError("interrupted after the first completion")
            assert [row.text for row in read_raw(raw)] == [correct]
            yield CompletedPrompt(
                meiji, Completion(malformed, 40, 22, 10, "length"), 0.5, 1.5, 2
            )

    class FakeMemory:
        unavailable = "nvidia-smi failed after retry"

        def __enter__(self) -> FakeMemory:
            self.resume = raw.stat().st_size > 0
            self.sample_timeouts = 2 if self.resume else 0
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def observed_peak(self) -> tuple[int | None, str | None]:
            return (None, self.unavailable) if self.resume else (100, None)

    monkeypatch.setattr(cli, "VllmBackend", FakeBackend)
    monkeypatch.setattr(cli, "GpuMemory", FakeMemory)
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path.parent)
    config = tmp_path / "input.json"
    config.write_text('{"fps":[10,1],"after_s":0.25,"size":[90,60]}', encoding="utf-8")
    flags = [
        *_args(dataset, sha, output),
        "--checkpoint",
        str(checkpoint),
        "--config",
        config.name,
        "--before-s",
        "0.5",
        "--size",
        "120x80",
        "--views",
        "soft_tennis=cam3",
        "--show-upstream-kind",
        "--batch-size",
        "2",
        "--answer-format",
        answer_format,
    ]
    with pytest.raises(RuntimeError, match="interrupted after the first completion"):
        cli.main(flags)
    with raw.open("ab") as handle:
        handle.write(b'{"candidate_id": "\xe3')
    before_resume = raw.read_bytes()
    with pytest.raises(ValueError, match="saved evaluation settings differ"):
        cli.main([*flags, "--resume", "--fps", "8"])
    with pytest.raises(ValueError, match="saved evaluation settings differ"):
        cli.main(
            [
                *flags,
                "--resume",
                "--answer-format",
                "clarified" if answer_format == "free" else "free",
            ]
        )
    assert raw.read_bytes() == before_resume

    shard = checkpoint / "model.safetensors"
    original = shard.read_bytes()
    shard.write_bytes(b"changed model weights!")
    with pytest.raises(ValueError, match="saved model file identity.*differs"):
        cli.main([*flags, "--resume"])
    assert raw.read_bytes() == before_resume
    shard.write_bytes(original)

    request_path = output / "run_request.json"
    request = json.loads(request_path.read_bytes())
    if answer_format in {"free", "tool_call"}:
        # Legacy M2 runs can omit all or part of the runtime settings.
        if answer_format == "free":
            del request["generation"]["answer_format"]
        del request["runtime_identity"]
        request_path.write_text(json.dumps(request), encoding="utf-8")
        record_path = output / "run.json"
        record = json.loads(record_path.read_bytes())
        del record["runtime_identity"]
        if answer_format == "free":
            del record["runtime"]
        else:
            del record["runtime"]["sampling_params"]
        record_path.write_text(json.dumps(record), encoding="utf-8")
    cli.main([*flags, "--resume"])
    assert json.loads(request_path.read_bytes())["runtime_identity"]["vllm"] == "0.34.0"
    rows = read_raw(raw)
    assert [row.text for row in rows] == [correct, malformed]
    assert [row.engine for row in rows] == ["vllm", "vllm"]
    assert [row.sample_index for row in rows] == [1, 0]
    assert rows[0].model_files_sha256 is not None
    assert [row.model_files_sha256 for row in rows] == [
        request["model_files_sha256"]
    ] * 2
    assert [row.finish_reason for row in rows] == ["stop", "length"]
    assert [row.stop_token_id for row in rows] == [248046, None]
    assert [row.reference.subtype for row in rows] == ["bounce", "bounce"]
    assert [row.visual_tokens for row in rows] == [25, 22]
    assert [row.inference_seconds for row in rows] == [1.5, 1.5]
    assert [row.peak_vram_mib for row in rows] == [100, None]
    assert rows[1].peak_vram_unavailable_reason == FakeMemory.unavailable
    assert score(rows) == score(list(reversed(rows)))
    assert f"{sha256_file(raw)}  raw.jsonl" in (output / "SHA256SUMS").read_text()
    rescored = tmp_path / "rescored.json"
    cli.main(["rescore", "--raw", str(raw), "--output", str(rescored)])
    assert rescored.read_bytes() == (output / "metrics.json").read_bytes()
    overall = json.loads(rescored.read_text())["overall"]
    assert overall["status_counts"]["resolved"] == 1
    assert overall["parse_error_reasons"] == {
        "missing_call" if answer_format == "tool_call" else "invalid_json": 1
    }
    performance = overall["performance"]
    assert performance["peak_vram_mib"] is None
    assert performance["peak_vram_unavailable_reasons"] == [FakeMemory.unavailable]
    run = json.loads((output / "run.json").read_text())
    assert run["peak_vram_mib"] is None
    assert run["peak_vram_unavailable_reasons"] == [FakeMemory.unavailable]

    reference = tmp_path / "reference.jsonl"
    optimized = tmp_path / "optimized.jsonl"
    matching = [
        rows[0].model_copy(update={"candidate_id": f"parity/{i}"}) for i in range(64)
    ]
    reference.write_text(
        "".join(row.model_dump_json() + "\n" for row in matching), encoding="utf-8"
    )
    optimized.write_text(
        "".join(
            row.model_copy(update={"engine": "transformers"}).model_dump_json() + "\n"
            for row in matching
        ),
        encoding="utf-8",
    )
    report = tmp_path / "parity.json"
    cli.main(
        [
            "compare",
            "--reference",
            str(reference),
            "--optimized",
            str(optimized),
            "--output",
            str(report),
        ]
    )
    metrics = json.loads(report.read_text(encoding="utf-8"))
    assert metrics["passed"] is True
    assert metrics["outcome_matches"] == metrics["text_matches"] == 64
