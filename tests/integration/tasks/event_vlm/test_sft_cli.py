import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

import src.tasks.event_vlm.sft.release as sft_release
from src.tasks.event_vlm.sft import __main__ as cli
from src.tasks.event_vlm.sft.release import read_meiji_recording_hashes
from src.tasks.event_vlm.sft.training import prepared, runner
from src.tasks.event_vlm.sft.training.config import TrainingConfig
from src.tasks.event_vlm.sft.training.text import render_tool_chat


def test_verify_resolves_project_relative_inputs_before_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "checkout"
    inputs = project / "data/event_vlm"
    inputs.mkdir(parents=True)
    release = project / "releases/sft"
    release.mkdir(parents=True)
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "PROJECT_ROOT", project)
    pin = "a" * 64
    sources, dataset = object(), object()

    def load_sources(inputs_path: Path, campaign_path: Path) -> object:
        assert (inputs_path, campaign_path) == (inputs, campaign)
        return sources

    def load_release(release_path: Path, inputs_path: Path, digest: str) -> object:
        assert (release_path, inputs_path, digest) == (release, inputs, pin)
        return dataset

    def verify(
        actual_sources: object, actual_dataset: object, digest: str
    ) -> dict[str, int]:
        assert (actual_sources, actual_dataset, digest) == (sources, dataset, pin)
        return {"held_out_teachers": 0}

    monkeypatch.setattr(cli.FrozenInputs, "load", staticmethod(load_sources))
    monkeypatch.setattr(cli.Release, "load", staticmethod(load_release))
    monkeypatch.setattr(cli, "verify", verify)
    cli.main(
        [
            "verify",
            "--campaign",
            str(campaign),
            "--dataset",
            "releases/sft",
            "--sha256",
            pin,
        ]
    )
    assert json.loads(capsys.readouterr().out) == {"held_out_teachers": 0}


def test_assemble_uses_match_raw_with_the_fixed_recording_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs, campaign, windows, match = (
        tmp_path / name for name in ("inputs", "campaign", "windows", "match_001")
    )
    for path in (inputs, campaign, windows, match / "raw"):
        path.mkdir(parents=True)
    media = b"The fixed camera recording"
    (match / "raw/cam2.mp4").write_bytes(media)
    (match / "match.json").write_text(json.dumps({"schema_version": 1, "match_id": "match_001"}))
    monkeypatch.setattr(sft_release, "MEIJI_RECORDING_SHA256", {
        "video_000/cam2": sha256(media).hexdigest(),
    })
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    sources = object()

    def load(input_root: Path, campaign_root: Path) -> object:
        assert (input_root, campaign_root) == (inputs, campaign)
        return sources

    def assemble(actual: object, web: Path, digest: str, match_root: Path, output: Path) -> None:
        assert (actual, web, digest, match_root, output) == (
            sources, windows, "b" * 64, match, tmp_path / "release",
        )
        assert read_meiji_recording_hashes(match_root, ["video_000/cam2"]) == {
            "video_000/cam2": sha256(media).hexdigest()
        }
        with pytest.raises(ValueError, match="No fixed Meiji recording mapping"):
            read_meiji_recording_hashes(match_root, ["video_001/cam2"])
        with pytest.raises(ValueError, match="No fixed Meiji recording mapping"):
            read_meiji_recording_hashes(tmp_path / "match_002", ["video_000/cam2"])

    monkeypatch.setattr(cli.FrozenInputs, "load", staticmethod(load))
    monkeypatch.setattr(cli, "assemble", assemble)
    cli.main([
        "assemble", "--inputs", "inputs", "--campaign", "campaign", "--web-windows", "windows",
        "--web-windows-sha256", "b" * 64, "--match", "match_001", "--output", "release",
    ])


@pytest.mark.parametrize(
    ("match_id", "media", "message"),
    (
        ("match_002", b"fixed camera", "Match registration ID"),
        ("match_001", b"different camera", "SHA-256 mismatch.*cam2.mp4"),
    ),
)
def test_fixed_sft_checks_registration_and_recording_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, match_id: str, media: bytes, message: str,
) -> None:
    match = tmp_path / "match_001"
    (match / "raw").mkdir(parents=True)
    (match / "raw/cam2.mp4").write_bytes(media)
    (match / "match.json").write_text(json.dumps({"schema_version": 1, "match_id": match_id}))
    monkeypatch.setattr(sft_release, "MEIJI_RECORDING_SHA256", {
        "video_000/cam2": sha256(b"fixed camera").hexdigest(),
    })
    with pytest.raises(ValueError, match=message):
        read_meiji_recording_hashes(match, ["video_000/cam2"])


def test_web_windows_rejects_a_file_as_a_preparation_root_before_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset, campaign, evidence = (
        tmp_path / name for name in ("dataset", "campaign", "jpeg")
    )
    for directory in (dataset, campaign, evidence):
        directory.mkdir()
    prepared = tmp_path / "prepared.json"
    prepared.touch()
    output = tmp_path / "windows"

    def unexpected_archive_load(*_paths: Path) -> None:
        pytest.fail("No archive may be opened before validating the supplied paths")

    monkeypatch.setattr(cli.WebArchive, "load", staticmethod(unexpected_archive_load))
    with pytest.raises(SystemExit) as error:
        cli.main(
            [
                "web-windows",
                "--dataset",
                str(dataset),
                "--campaign",
                str(campaign),
                "--prepared",
                str(prepared),
                "--evidence-cache",
                str(evidence),
                "--output",
                str(output),
            ]
        )
    assert error.value.code == 2
    assert (
        "event_vlm.sft.prepared must be an existing directory"
        in capsys.readouterr().err
    )
    assert not output.exists()


@pytest.mark.parametrize(("command", "model"), (("train", "M2"), ("train-m4", "M4")))
def test_train_passes_model_and_validated_paths_to_the_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, model: str
) -> None:
    project = tmp_path / "checkout"
    project.mkdir()
    inputs = tmp_path / "train"
    cache = tmp_path / "hub"
    prepared = tmp_path / "train-prepared"
    checkpoint = tmp_path / "previous" / "step-000003"
    for directory in (inputs, cache, checkpoint, prepared):
        directory.mkdir(parents=True)
    source = (
        Path(__file__).resolve().parents[4]
        / f"src/tasks/event_vlm/sft/training/{model.lower()}-a1.json"
    )
    config = project / "training.json"
    values = json.loads(source.read_bytes())
    if command == "train-m4":
        del values["model"]  # Exercise the original M4 configuration.
    config.write_text(json.dumps(values), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "PROJECT_ROOT", project)
    received: list[dict[str, Any]] = []
    run_training = runner.train

    def train(**kwargs: object) -> None:
        received.append(kwargs)

    monkeypatch.setattr(runner, "train", train)
    args = [
        command,
        "--config",
        "training.json",
        "--inputs",
        str(inputs),
        "--cache",
        str(cache),
        "--prepared-inputs",
        str(prepared),
        "--prepared-sha256",
        "c" * 64,
        "--resume",
        str(checkpoint),
        "--output",
        "runs/attempt-2",
        "--manifest-sha256",
        "a" * 64,
        "--commit",
        "b" * 40,
        "--smoke-examples",
        "16",
    ]
    cli.main(args)
    assert received == [
        {
            "cfg": TrainingConfig.model_validate({**values, "model": model}),
            "data_root": inputs,
            "prepared_root": prepared,
            "prepared_sha256": "c" * 64,
            "answer_format": "tool_call",
            "cache": cache,
            "resume": checkpoint,
            "output": project / "runs/attempt-2",
            "manifest_sha256": "a" * 64,
            "commit": "b" * 40,
            "precision": "bf16",
            "drive_output": None,
            "segment_seconds": 36000,
            "smoke_examples": 16,
            "checkpoint_at_step": None,
            "stop_after_step": None,
            "micro_batch": 1,
            "checkpointing": "full",
            "attention": "flash_attention_2",
            "reference_kernels": False,
            "data_workers": 2,
            "mixed_mode": False,
        }
    ]
    with pytest.raises(ValueError, match="requires the shared tool-call format"):
        run_training(**{**received[0], "answer_format": "json", "smoke_examples": None})
    if model == "M2":
        config.write_text(json.dumps({**values, "model": "M3"}), encoding="utf-8")
        with pytest.raises(SystemExit) as rejected:
            cli.main(args)
        assert rejected.value.code == 2
        assert len(received) == 1


def test_prepare_train_text_reuses_pinned_vision_for_the_shared_renderer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs, cache, output = (tmp_path / name for name in ("train", "hub", "prepared"))
    for directory in (inputs, cache, output):
        directory.mkdir()
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)

    def prepare_text_inputs(*args: object, **kwargs: object) -> dict[str, int]:
        assert args == (inputs, "a" * 64, cache, output, "b" * 64)
        assert kwargs == {
            "max_length": 8192,
            "answer_format": "tool_call",
            "render": render_tool_chat,
            "model": "M2",
        }
        return {"examples": 3349}

    monkeypatch.setattr(prepared, "prepare_text_inputs", prepare_text_inputs)
    cli.main(
        [
            "prepare-train-text",
            "--model",
            "M2",
            "--inputs",
            "train",
            "--cache",
            "hub",
            "--output",
            "prepared",
            "--manifest-sha256",
            "a" * 64,
            "--vision-sha256",
            "b" * 64,
        ]
    )
    assert json.loads(capsys.readouterr().out) == {"examples": 3349}


def test_unpack_requires_an_archive_file_before_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unexpected_unpack(*_args: object) -> None:
        pytest.fail("No unpack may start before validating the archive path")

    monkeypatch.setattr(cli, "unpack_train", unexpected_unpack)
    output = tmp_path / "train"
    with pytest.raises(SystemExit) as error:
        cli.main(
            [
                "unpack-train",
                "--archive",
                str(tmp_path),
                "--archive-sha256",
                "a" * 64,
                "--manifest-sha256",
                "b" * 64,
                "--output",
                str(output),
            ]
        )
    assert error.value.code == 2
    assert "event_vlm.sft.archive must be an existing file" in capsys.readouterr().err
    assert not output.exists()
