from __future__ import annotations

import json
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import requests
from PIL import Image

from src.synthetic_data_generation.appearance.generation import (
    next_request,
    record_result,
)
from src.synthetic_data_generation.appearance.openai_api import (
    generate_next,
)
from src.synthetic_data_generation.appearance.workspace import (
    load_manifest,
    prepare,
    save_manifest,
    sha256,
)
from tests.support.synthetic_data_generation.appearance.workflow_fixtures import (
    accept_next,
    api_response,
)
from tests.support.synthetic_data_generation.appearance.workflow_fixtures import (
    api_variant as api_variant,
)
from tests.support.synthetic_data_generation.appearance.workflow_fixtures import (
    variant as variant,
)


def test_prepare_copies_and_resume_verifies_source(variant: Path) -> None:
    manifest = load_manifest(variant)
    source = manifest.config.source_workspace / "frames/images/frame_000000.jpg"
    snapshot = variant / "inputs/targets/frame_000000.jpg"
    assert source.stat().st_ino != snapshot.stat().st_ino
    assert prepare(manifest.config) == manifest
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Original source artifact changed"):
        prepare(manifest.config)


def test_request_resume_is_stable_and_prompts_are_locked(variant: Path) -> None:
    request = next_request(variant)
    assert next_request(variant) == request
    assert len((variant / "generation/requests.jsonl").read_text().splitlines()) == 1
    (variant / "prompts/transfer.txt").write_text("changed")
    with pytest.raises(ValueError, match="Fixed prompt changed"):
        next_request(variant)


def test_api_uses_exact_model_and_order_then_reuses_saved_response(
    api_variant: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = []

    def post(url: str, **kwargs: object) -> requests.Response:
        assert url == "https://api.openai.com/v1/images/edits"
        data = kwargs["data"]
        assert isinstance(data, dict)
        assert data["model"] == "gpt-image-2.5-sunburst-2026-09-08"
        assert data["size"] == "1536x864"
        assert "input_fidelity" not in data
        assert "seed" not in data
        files = kwargs["files"]
        assert isinstance(files, list)
        assert all(name == "image[]" for name, _ in files)
        paths = [Path(stream.name) for _, (_, stream, _) in files]
        captured.append(paths)
        return api_response()

    monkeypatch.setattr(requests, "post", post)
    result = generate_next(api_variant)
    assert len(captured[0]) == 1
    assert captured[0][0].name == "reference-source.png"
    assert generate_next(api_variant)["cached"] is True
    assert len(captured) == 1
    record_result(
        api_variant,
        result["request_id"],
        Path(result["path"]),
        accepted=True,
        review_notes="Synthetic API reference",
    )
    target = generate_next(api_variant)
    assert captured[1][0] == api_variant / "reference/clay.png"
    assert captured[1][1] == api_variant / "inputs/generation/frame_000000.png"
    assert target["metadata"]["api_request_id"] == "req-fixture"
    assert target["metadata"]["usage"] == {"total_tokens": 10}
    for path in api_variant.rglob("*.json"):
        assert "sk-test-never-log" not in path.read_text()


@pytest.mark.parametrize("terminal_state", ["failed", "cancelled"])
def test_finalize_uses_public_import_and_queue_uses_common_root(
    variant: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal_state: str
) -> None:
    from src.synthetic_data_generation.appearance import nht

    for _ in range(5):
        accept_next(variant, tmp_path)
    manifest = load_manifest(variant)
    calls = []

    def invoke(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        calls.append((command, kwargs))
        if command[0] == "nht-reconstruct":
            target = Path(command[command.index("--workspace") + 1])
            assert "--prepare-only" in command
            assert command[command.index("--from-stage") + 1] == "nht_training"
            shutil.copytree(
                manifest.config.source_workspace / "sfm/model", target / "sfm/model"
            )
            shutil.copytree(variant / "generation/accepted", target / "frames/images")
            (target / "import-provenance.json").write_text(
                json.dumps(
                    {
                        "image_names": [frame.name for frame in manifest.frames],
                        "validation_names": [
                            frame.name
                            for frame in manifest.frames
                            if frame.split == "validation"
                        ],
                    }
                )
            )
            return subprocess.CompletedProcess(command, 0, "", "")
        if command[2] == "add":
            assert (
                "--resource" in command
                and command[command.index("--resource") + 1] == "all"
            )
            environment = kwargs["env"]
            assert isinstance(environment, dict)
            assert environment["TRAINING_QUEUE_DIR"] == str(
                tmp_path / "main/.training_queue"
            )
            number = sum(c[0] == "bash" and c[2] == "add" for c, _ in calls)
            job = tmp_path / f"main/.training_queue/jobs/fixture-{number}.job"
            job.parent.mkdir(parents=True, exist_ok=True)
            job.touch()
            return subprocess.CompletedProcess(command, 0, f"queued: {job.name}\n", "")
        assert command[2] == "start"
        return subprocess.CompletedProcess(
            command, 1, "", "worker already running (PID 123)."
        )

    monkeypatch.setattr(subprocess, "run", invoke)
    assert nht.finalize(variant)["status"] == "finalized"
    assert nht.finalize(variant)["status"] == "finalized"
    assert sum(command[0] == "nht-reconstruct" for command, _ in calls) == 1
    monkeypatch.setattr(nht, "save_code_provenance", lambda *args: None)
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *args, **kwargs: str(tmp_path / "main/.git") + "\n",
    )
    monkeypatch.setenv("CODEX_THREAD_ID", "test-session")
    nht.enqueue_training(variant)
    nht.enqueue_training(variant)
    assert (
        sum(command[0] == "bash" and command[2] == "add" for command, _ in calls) == 1
    )
    queued_job = tmp_path / "main/.training_queue/jobs/fixture-1.job"
    queued_job.unlink()
    with pytest.raises(ValueError, match="no matching job"):
        nht.enqueue_training(variant)
    queued_job.touch()
    failed_job = tmp_path / "main/.training_queue/failed/fixture-1.job"
    failed_job.parent.mkdir(parents=True)
    queued_job.replace(failed_job)
    with pytest.raises(ValueError, match="training_retry=true"):
        nht.enqueue_training(variant)
    nht.enqueue_training(variant, retry_failed_job=True)
    assert (
        sum(command[0] == "bash" and command[2] == "add" for command, _ in calls) == 2
    )
    assert (variant / "provenance/queue-attempts/fixture-1.job.json").is_file()

    # A killed launcher can leave its manifest in training. Recovery requires
    # terminal queue proof, not just an explicit retry flag or an unlocked file.
    interrupted = load_manifest(variant)
    interrupted.status = "training"
    save_manifest(variant, interrupted)
    queued_job = tmp_path / "main/.training_queue/jobs/fixture-2.job"
    running_job = tmp_path / "main/.training_queue/running/fixture-2.job"
    running_job.parent.mkdir(parents=True)
    queued_job.replace(running_job)
    with pytest.raises(ValueError, match="Only a failed/cancelled"):
        nht.enqueue_training(variant, retry_failed_job=True)
    assert load_manifest(variant).status == "training"
    terminal_job = tmp_path / f"main/.training_queue/{terminal_state}/fixture-2.job"
    terminal_job.parent.mkdir(parents=True, exist_ok=True)
    terminal_job.touch()
    with pytest.raises(ValueError, match="conflicting job states"):
        nht.enqueue_training(variant, retry_failed_job=True)
    running_job.unlink()
    # Terminal proof remains available after the queue's history collection.
    from src.utils.training_queue import RETENTION_NS

    completion = tmp_path / "main/.training_queue/control/completions/fixture-2.json"
    completion.parent.mkdir(parents=True)
    completion.write_text(json.dumps(dict(version=1, job="fixture-2.job", state=terminal_state,
                                          finished_at_ns=1, retention_started_at_ns=1,
                                          time_source="recorded", expired_at_ns=RETENTION_NS + 2)))
    terminal_job.unlink()
    assert nht.finalize(variant)["status"] == "training"
    nht.enqueue_training(variant, retry_failed_job=True)
    assert load_manifest(variant).status == "finalized"
    archived = variant / "provenance/queue-attempts/fixture-2.job.manifest.json"
    assert json.loads(archived.read_text())["status"] == "training"
    assert (
        sum(command[0] == "bash" and command[2] == "add" for command, _ in calls) == 3
    )

    monkeypatch.delenv("TENNIS_RUN_ID", raising=False)
    with pytest.raises(ValueError, match="shared training queue"):
        nht.execute_training(variant)
    monkeypatch.setenv("TENNIS_RUN_ID", "fixture")

    def interrupt(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess, "run", interrupt)
    with pytest.raises(KeyboardInterrupt):
        nht.execute_training(variant)
    assert load_manifest(variant).status == "failed"


def test_serial_generation_waits_for_batch_result_without_sending_twice(
    api_variant: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.synthetic_data_generation.appearance import batch, openai_api

    reference = tmp_path / "shared-reference.png"
    Image.new("RGB", (1536, 864), (160, 60, 20)).save(reference)
    batch.import_reference(api_variant, reference, review_notes="Fixture reference")
    posting, release_response = threading.Event(), threading.Event()
    serial_entered, serial_cache_checked = threading.Event(), threading.Event()
    serial_thread = []
    calls = []
    execute = openai_api.execute_request
    saved = openai_api._saved_result

    def post(*args: object, **kwargs: object) -> requests.Response:
        calls.append(1)
        posting.set()
        assert release_response.wait(120)
        return api_response()

    def serial_execute(*args: Any, **kwargs: Any) -> dict[str, Any]:
        serial_thread.append(threading.get_ident())
        serial_entered.set()
        result: dict[str, Any] = execute(*args, **kwargs)
        return result

    def observe_saved(*args: Any, **kwargs: Any) -> dict[str, Any] | None:
        if serial_thread and threading.get_ident() == serial_thread[0]:
            serial_cache_checked.set()
        result: dict[str, Any] | None = saved(*args, **kwargs)
        return result

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(openai_api, "execute_request", serial_execute)
    monkeypatch.setattr(openai_api, "_saved_result", observe_saved)
    with ThreadPoolExecutor(max_workers=2) as pool:
        batch_result = pool.submit(
            batch.generate_batch, api_variant, indices=[0], start_interval_seconds=0
        )
        try:
            assert posting.wait(120)
            serial_result = pool.submit(generate_next, api_variant)
            assert serial_entered.wait(120)
            # The serial caller cannot inspect the cache/inflight state while
            # the batch owns this attempt, even though their root locks differ.
            assert not serial_cache_checked.wait(0.2)
        finally:
            release_response.set()
        assert serial_result.result(timeout=120)["cached"] is True
        assert batch_result.result(timeout=120)["generated_or_cached"] == 1
    assert len(calls) == 1
    assert len(list(api_variant.rglob("api-call-*.json"))) == 1


def test_model_comparison_sends_identical_inputs_and_reuses_results(
    api_variant: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.synthetic_data_generation.appearance.comparison import compare_models

    reference = tmp_path / "clay-reference.png"
    Image.new("RGB", (32, 18), (150, 60, 20)).save(reference)
    captured = []

    def post(url: str, **kwargs: object) -> requests.Response:
        data = kwargs["data"]
        files = kwargs["files"]
        assert isinstance(data, dict) and isinstance(files, list)
        captured.append((dict(data), [stream.read() for _, (_, stream, _) in files]))
        return api_response()

    monkeypatch.setattr(requests, "post", post)
    root = tmp_path / "comparison"
    config = load_manifest(api_variant).config
    result = compare_models(config, root, reference, 0)
    assert Path(result["comparison_image"]).is_file()
    assert len(captured) == 2

    first, second = captured
    assert {first[0]["model"], second[0]["model"]} == {
        "gpt-image-2.5-sunburst-2026-09-08",
        "gpt-image-2.5-flare-2026-09-08",
    }
    assert first[1] == second[1]
    assert {key: value for key, value in first[0].items() if key != "model"} == {
        key: value for key, value in second[0].items() if key != "model"
    }
    compare_models(config, root, reference, 0)
    assert len(captured) == 2


def test_batch_preserves_review_gate_and_resumes_without_new_calls(
    api_variant: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.synthetic_data_generation.appearance.batch import (
        generate_batch,
        import_reference,
    )

    reference = tmp_path / "approved-reference.png"
    Image.new("RGB", (1536, 864), (155, 65, 25)).save(reference)
    import_reference(api_variant, reference, review_notes="Known fixture reference")
    calls = []

    def post(*args: object, **kwargs: object) -> requests.Response:
        calls.append(1)
        return api_response()

    monkeypatch.setattr(requests, "post", post)
    generate_batch(api_variant, indices=[0, 9], start_interval_seconds=0)
    assert len(calls) == 2
    manifest = load_manifest(api_variant)
    assert manifest.pending is None and all(
        frame.accepted_attempt is None for frame in manifest.frames
    )
    cached = generate_next(api_variant)
    assert cached["cached"] is True and len(calls) == 2
    record_result(
        api_variant,
        cached["request_id"],
        Path(cached["path"]),
        accepted=True,
        review_notes="Known fixture geometry",
    )
    generate_batch(api_variant, indices=[0, 9], start_interval_seconds=0)
    assert len(calls) == 2
    Image.new("RGB", (1536, 864), "black").save(api_variant / "reference/clay.png")
    with pytest.raises(ValueError, match="Imported fixed reference changed"):
        generate_batch(api_variant, start_interval_seconds=0)


def test_reuse_comparison_requires_identical_model_prompt_and_inputs(
    api_variant: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.synthetic_data_generation.appearance.batch import (
        import_reference,
        reuse_comparison,
    )
    from src.synthetic_data_generation.appearance.comparison import compare_models

    reference = tmp_path / "reference-reuse.png"
    Image.new("RGB", (1536, 864), (150, 60, 25)).save(reference)
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: api_response())
    comparison = tmp_path / "paid-comparison"
    compare_models(load_manifest(api_variant).config, comparison, reference, 0)
    import_reference(
        api_variant,
        comparison / "inputs/reference.png",
        review_notes="Reviewed comparison reference",
    )
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: pytest.fail("Reuse must not call the API"),
    )
    with pytest.raises(ValueError, match="identical inputs and generation parameters"):
        reuse_comparison(api_variant, comparison / "flare")
    result = reuse_comparison(api_variant, comparison / "sunburst")
    reviewed = record_result(
        api_variant,
        result["request_id"],
        Path(result["path"]),
        accepted=True,
        review_notes="Reviewed cached comparison",
    )
    assert reviewed.accepted
    assert reviewed.tool_metadata["new_api_call"] is False


def test_derived_variant_preserves_paid_results_and_parent(
    api_variant: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.synthetic_data_generation.appearance.derived import derive_variant

    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: api_response())
    while load_manifest(api_variant).status != "ready":
        generated = generate_next(api_variant)
        record_result(
            api_variant,
            generated["request_id"],
            Path(generated["path"]),
            accepted=True,
            review_notes="Explicit parent fixture review",
        )
    parent_hash = sha256(api_variant / "manifest.json")
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: pytest.fail("Derivation must not call API"),
    )
    output = tmp_path / "derived"
    result = derive_variant(
        api_variant, output, scene_id="derived", sample_count=6, max_steps=30000
    )
    assert result["reused_images"] == 4 and result["new_images_required"] == 2
    manifest = load_manifest(output)
    assert manifest.status == "generating" and manifest.config.max_steps == 30000
    assert sum(frame.accepted_attempt is not None for frame in manifest.frames) == 4
    assert not (output / "reconstruction").exists()
    for frame in load_manifest(api_variant).frames:
        parent_image = api_variant / "generation/accepted" / frame.name
        child_image = output / "generation/accepted" / frame.name
        assert sha256(parent_image) == sha256(child_image)
        assert parent_image.stat().st_ino != child_image.stat().st_ino
    assert (
        derive_variant(
            api_variant, output, scene_id="derived", sample_count=6, max_steps=30000
        )
        == result
    )
    assert sha256(api_variant / "manifest.json") == parent_hash
    with pytest.raises(ValueError, match="different configuration"):
        derive_variant(
            api_variant, output, scene_id="derived", sample_count=7, max_steps=30000
        )
