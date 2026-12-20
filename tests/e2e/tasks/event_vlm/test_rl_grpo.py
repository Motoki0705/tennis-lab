from __future__ import annotations

import contextlib
import dataclasses
import json
import re
import shutil
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from src.tasks.event_vlm.db_qa import sha256_file_stream
from src.tasks.event_vlm.db_qa.bundle import pack_db_qa_media_bundle
from src.tasks.event_vlm.rl import __main__ as rl_cli
from src.tasks.event_vlm.rl import grpo, rollout_vllm, runner
from src.tasks.event_vlm.rl.config import GrpoConfig
from src.tasks.event_vlm.rl.grpo import (
    GroupRollout,
)
from src.tasks.event_vlm.rl.reference import (
    REFERENCE_DIR,
    REFERENCE_NAME,
    REFERENCE_STATE,
    initial_reference,
)
from src.tasks.event_vlm.rl.round_metrics import ROUND_METRICS
from src.tasks.event_vlm.sft.training.checkpoint import ADAPTER_WEIGHTS, STATE
from src.utils.artifact_store.rclone import ArtifactStoreError, RcloneArtifactStore
from src.utils.io import read_jsonl, write_json_atomic, write_jsonl
from tests.support.tasks.event_rl import (
    _CpuMixedAdapter,
    _RoundFiles,
)
from tests.support.tasks.event_rl import round_files as round_files
from tests.support.tasks.event_sft import (
    _make_db_qa_record,
)


def test_rollout_cli_requires_v2_records_and_explicit_legacy_repack(
    round_files: _RoundFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = round_files.root / "legacy-run"
    qa = _make_db_qa_record(cameras=2)
    other_bundle = round_files.root / "different-records-v2"
    pack_db_qa_media_bundle([qa], round_files.raw, other_bundle)
    different_encoding = round_files.root / "different-encoding-v2"
    original_record = type(qa).model_validate_json(round_files.qa_jsonl.read_bytes())
    pack_db_qa_media_bundle(
        [original_record], round_files.raw, different_encoding, jpeg_quality=85
    )

    flag = "--allow-repacked-v2-bundle"
    plan = round_files.plan(run, bundle=different_encoding)
    with pytest.raises(ValueError, match="bundle SHA mismatch"):
        round_files.rollout(plan, flag, bundle=different_encoding)

    v1 = round_files.root / "bundle-v1"
    write_json_atomic(
        v1 / "manifest.json", {"schema_version": "event_vlm.db_qa_media_bundle.v1"}
    )
    prepared = json.loads(round_files.prepared_manifest.read_bytes())
    prepared["db_qa_bundle_sha256"] = sha256_file_stream(v1 / "manifest.json")
    del prepared["db_qa_bundle_schema_version"]
    for field in ("meiji_camera_seed", "meiji_min_cameras", "meiji_max_cameras"):
        del prepared[field]
    for row in prepared["metadata"]:
        del row["cameras"]
    write_json_atomic(round_files.prepared_manifest, prepared)
    monkeypatch.setattr(
        rollout_vllm,
        "_LEGACY_3696_PREPARED_SHA256",
        sha256_file_stream(round_files.prepared_manifest),
    )

    plan = round_files.plan(run, bundle=v1)
    with pytest.raises(ValueError, match="missing the v2 record contract"):
        round_files.rollout(plan, flag, bundle=v1)
    plan = round_files.plan(run, bundle=other_bundle)
    with pytest.raises(ValueError, match="bundle record SHA-256 mismatch"):
        round_files.rollout(plan, flag, bundle=other_bundle)
    plan = round_files.plan(run)
    with pytest.raises(ValueError, match="bundle SHA mismatch"):
        round_files.rollout(plan)
    round_files.rollout(plan, flag)
    manifest = json.loads(Path(plan["rollouts_manifest_file"]).read_bytes())
    assert manifest["db_qa_bundle_sha256"] == sha256_file_stream(
        round_files.bundle / "manifest.json"
    )
    assert manifest["db_qa_jsonl_sha256"] == sha256_file_stream(round_files.qa_jsonl)
    round_files.qa_jsonl.write_bytes(round_files.qa_jsonl.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch at .*qa.jsonl"):
        round_files.rollout(plan, flag)


def test_chunked_round_cli_binds_policy_plan_and_ordered_cameras(
    round_files: _RoundFiles,
) -> None:
    config = GrpoConfig.load(round_files.config)
    write_json_atomic(
        round_files.config,
        dataclasses.asdict(
            dataclasses.replace(config, max_length=11920, max_new_tokens=5120)
        ),
    )
    run_a, run_b = (round_files.root / name for name in ("run-a", "run-b"))
    plan_a = round_files.plan(run_a, base=round_files.base)
    plan_b = round_files.plan(run_b)
    with pytest.raises(ValueError, match="Round plan base_checkpoint mismatch"):
        round_files.rollout(plan_b, "--base-checkpoint", str(round_files.base))
    with pytest.raises(ValueError, match="Round plan round_index mismatch"):
        round_files.rollout(plan_a, "--round-index", "1")
    with pytest.raises(ValueError, match="Round plan camera_seed mismatch"):
        round_files.rollout(plan_a, "--camera-seed", "12")

    round_files.rollout(plan_b)
    round_files.train(run_b, plan_b)
    round_files.rollout(plan_a)
    manifest_path = Path(plan_a["rollouts_manifest_file"])
    rollouts_path = Path(plan_a["rollouts_file"])
    original_manifest, original_rollouts = (
        manifest_path.read_bytes(),
        rollouts_path.read_bytes(),
    )
    manifest = json.loads(original_manifest)
    assert manifest["plan_sha256"] == sha256_file_stream(Path(plan_a["plan_file"]))
    assert manifest["rollouts_jsonl_sha256"] == sha256_file_stream(rollouts_path)
    assert {row["source_kind"]: row["camera_ids"] for row in manifest["prompts"]} == {
        "web_a1": ["cam0"],
        "meiji_a1_multicam": ["cam1", "cam0"],
        "db_qa": ["cam0", "cam1"],
    }

    manifest_path.write_bytes(Path(plan_b["rollouts_manifest_file"]).read_bytes())
    rollouts_path.write_bytes(Path(plan_b["rollouts_file"]).read_bytes())
    with pytest.raises(ValueError, match="Rollout manifest plan_sha256 mismatch"):
        round_files.train(run_a, plan_a, base=round_files.base)
    wrong_run = json.loads(manifest_path.read_bytes())
    wrong_run["plan_sha256"] = manifest["plan_sha256"]
    write_json_atomic(manifest_path, wrong_run)
    with pytest.raises(ValueError, match="Rollout manifest base_checkpoint mismatch"):
        round_files.train(run_a, plan_a, base=round_files.base)

    manifest_path.write_bytes(original_manifest)
    rows = [json.loads(line) for line in original_rollouts.splitlines()]
    meiji = next(row for row in rows if row["source_kind"] == "meiji_a1_multicam")
    meiji["camera_ids"] = ["cam2", "cam3"]
    assert meiji["layout"] == "separate"
    write_jsonl(rollouts_path, rows)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        round_files.train(run_a, plan_a, base=round_files.base)
    manifest["rollouts_jsonl_sha256"] = sha256_file_stream(rollouts_path)
    manifest["prompts"][rows.index(meiji)]["camera_ids"] = meiji["camera_ids"]
    write_json_atomic(manifest_path, manifest)
    with pytest.raises(
        ValueError, match="Rollout for meiji/train/b camera_ids mismatch"
    ):
        round_files.train(run_a, plan_a, base=round_files.base)

    manifest_path.write_bytes(original_manifest)
    rollouts_path.write_bytes(original_rollouts)
    base_weights = round_files.base / "model.safetensors"
    original_base = base_weights.read_bytes()
    base_weights.write_bytes(b"replaced base weights")
    with pytest.raises(ValueError, match="Round plan base_model_files_sha256 mismatch"):
        round_files.train(run_a, plan_a, base=round_files.base)
    base_weights.write_bytes(original_base)
    round_files.train(run_a, plan_a, base=round_files.base)
    next_plan = round_files.plan(run_a, base=round_files.base)
    assert next_plan["round_index"] == 1
    other_adapter = run_b / "checkpoints" / "epoch-01" / "adapter"
    with pytest.raises(ValueError, match="Round plan adapter_dir mismatch"):
        round_files.rollout(next_plan, "--adapter", str(other_adapter))
    round_files.rollout(next_plan)
    next_manifest_path = Path(next_plan["rollouts_manifest_file"])
    next_manifest = next_manifest_path.read_bytes()
    write_json_atomic(
        next_manifest_path,
        {**json.loads(next_manifest), "adapter_dir": str(other_adapter)},
    )
    with pytest.raises(ValueError, match="Rollout manifest adapter_dir mismatch"):
        round_files.train(run_a, next_plan, base=round_files.base)
    next_manifest_path.write_bytes(next_manifest)
    adapter_weights = Path(next_plan["resume_checkpoint"]) / ADAPTER_WEIGHTS
    original_weights = adapter_weights.read_bytes()
    adapter_weights.write_bytes(b"replaced adapter weights")
    with pytest.raises(ValueError, match="Round plan adapter_files_sha256 mismatch"):
        round_files.train(run_a, next_plan, base=round_files.base)
    adapter_weights.write_bytes(original_weights)
    hidden_file = adapter_weights.parent / ".aux"
    hidden_file.write_bytes(b"extra adapter file")
    with pytest.raises(ValueError, match="Round plan adapter_files_sha256 mismatch"):
        round_files.train(run_a, next_plan, base=round_files.base)
    hidden_file.unlink()
    round_files.train(run_a, next_plan, base=round_files.base)
    state = json.loads((run_a / "round_state.json").read_bytes())
    assert state["schedule_completed"] is True
    assert state["latest_step"] == 4
    metrics = read_jsonl(run_a / ROUND_METRICS)
    assert [
        (row["round_number"], row["step_end"], row["completions"]) for row in metrics
    ] == [(1, 2, 6), (2, 4, 6)]
    assert [row["kl_mean"] for row in metrics] == [None, None]


def test_plan_round_checks_explicit_camera_ids_in_prepared_metadata(
    round_files: _RoundFiles,
) -> None:
    prepared = json.loads(round_files.prepared_manifest.read_bytes())
    row = next(
        row for row in prepared["metadata"] if row["source_kind"] == "meiji_a1_multicam"
    )
    assert row["cameras"] == ["cam1", "cam0"]
    row["cameras"] = ["cam2", "cam3"]
    write_json_atomic(round_files.prepared_manifest, prepared)
    with pytest.raises(
        ValueError, match="Mixed prepared metadata for meiji/train/b cameras mismatch"
    ):
        round_files.plan(round_files.root / "mismatched-cameras")


def test_sync_drive_retries_verified_checkpoint_without_training(
    round_files: _RoundFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = round_files.root / "drive-run"
    plan = round_files.plan(run)
    round_files.rollout(plan)
    config = round_files.root / "rclone.conf"
    config.touch(mode=0o600)
    monkeypatch.setenv("RCLONE_CONFIG", str(config))
    remote = "drive:experiments/drive-run"
    fail = True
    uploaded: list[str] = []

    def fake_rclone(
        self: RcloneArtifactStore, command: str, *args: str, **kwargs: Any
    ) -> None:
        if command == "moveto":
            if fail and args[1].endswith("/round_state.json"):
                raise ArtifactStoreError("round state upload failed")
            uploaded.append(args[1])

    monkeypatch.setattr(RcloneArtifactStore, "_run", fake_rclone)
    with pytest.raises(ArtifactStoreError, match="round state upload failed"):
        round_files.train(run, plan, "--drive-output", remote)
    state_path = run / "round_state.json"
    state = json.loads(state_path.read_bytes())
    assert state["completed_rounds"] == 1
    assert state["drive_synced"] is False
    steps = read_jsonl(run / "updates.jsonl")
    checkpoint = Path(state["latest_checkpoint"])
    weights = checkpoint / ADAPTER_WEIGHTS
    original_weights = weights.read_bytes()
    args = [
        "sync-drive",
        "--run-dir",
        str(run),
        "--remote-dir",
        remote,
        "--round-index",
        "0",
    ]
    uploaded.clear()
    with pytest.raises(ValueError, match="Expected latest completed round_index 0"):
        rl_cli.main([*args[:-1], "1"])
    assert not uploaded
    weights.write_bytes(b"corrupted adapter")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        rl_cli.main(args)
    assert not uploaded
    weights.write_bytes(original_weights)
    fail = False
    rl_cli.main(args)
    assert uploaded[0] == f"{remote}/checkpoints/epoch-01/{ADAPTER_WEIGHTS}"
    assert uploaded[-2] == f"{remote}/{ROUND_METRICS}"
    assert uploaded[-1] == f"{remote}/round_state.json"
    synced = json.loads(state_path.read_bytes())
    assert synced["drive_synced"] is True
    assert synced["drive_remote_dir"] == remote
    assert synced["latest_checkpoint"] == str(checkpoint)
    assert synced["next_round_index"] == 1
    assert read_jsonl(run / "updates.jsonl") == steps

    # The new attempt sees the verified checkpoint and only the records through
    # the Drive pointer, even if a later attempt had started publishing metrics.
    metrics = read_jsonl(run / ROUND_METRICS)
    write_jsonl(run / ROUND_METRICS, [*metrics, {"round_number": 2}])

    def fake_fetch(self: RcloneArtifactStore, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run / path.relative_to(self.local_root), path)

    monkeypatch.setattr(RcloneArtifactStore, "fetch_file", fake_fetch)
    resumed = run.parent / "restored"
    resumed.mkdir()
    rl_cli.main(
        ["meiji-4451", "restore", "--remote-dir", remote, "--output", str(resumed)]
    )
    assert read_jsonl(resumed / ROUND_METRICS) == [
        {**row, "reference": initial_reference(), "reference_reset": None}
        for row in metrics
    ]
    new_plan = round_files.plan(resumed)
    assert new_plan["step_start"] == synced["latest_step"]
    assert new_plan["adapter_dir"] == str(resumed / "checkpoints/epoch-01/adapter")
    round_files.rollout(new_plan)
    round_files.train(resumed, new_plan)
    assert [row["step_end"] for row in read_jsonl(resumed / ROUND_METRICS)] == [2, 4]


def _tree(root: Path) -> dict[str, bytes | None]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes() if path.is_file() else None
        for path in sorted(root.rglob("*"))
    }


def test_restore_refuses_existing_targets_before_writing(
    round_files: _RoundFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = round_files.root / "source-run"
    remote = "drive:experiments/source-run"
    rclone_config = round_files.root / "rclone.conf"
    rclone_config.touch(mode=0o600)
    monkeypatch.setenv("RCLONE_CONFIG", str(rclone_config))
    monkeypatch.setattr(RcloneArtifactStore, "publish_file", lambda self, path: None)
    fetched: list[Path] = []

    def fake_fetch(self: RcloneArtifactStore, path: Path) -> None:
        fetched.append(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / path.relative_to(self.local_root), path)

    monkeypatch.setattr(RcloneArtifactStore, "fetch_file", fake_fetch)
    plan = round_files.plan(source)
    round_files.rollout(plan)
    round_files.train(source, plan, "--drive-output", remote)

    def new_attempt(name: str) -> Path:
        # The launcher pins the inputs before it restores the previous run.
        output = round_files.root / name
        write_json_atomic(output / "inputs.json", {"schema_version": 1})
        return output

    def restore(output: Path) -> None:
        rl_cli.main(
            ["meiji-4451", "restore", "--remote-dir", remote, "--output", str(output)]
        )

    fresh = new_attempt("fresh")
    restore(fresh)
    created = {path.name: path.is_dir() for path in sorted(fresh.iterdir())}
    assert created == {
        "checkpoints": True,
        "inputs.json": False,
        ROUND_METRICS: False,
        "round_state.json": False,
        "run.json": False,
        "updates.jsonl": False,
    }
    del created["inputs.json"]
    for name, is_dir in created.items():
        output = new_attempt(f"existing-{name}")
        target = output / name
        if is_dir:
            target.mkdir()
        else:
            target.write_bytes(b"earlier attempt\n")
        before = _tree(output)
        fetched.clear()
        with pytest.raises(FileExistsError, match=re.escape(str(target))):
            restore(output)
        assert _tree(output) == before
        assert not fetched

    # A job that stopped in its first round leaves logs but no round_state.json.
    stopped = new_attempt("stopped")
    plan = round_files.plan(stopped)
    round_files.rollout(plan)

    def stop(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("job stopped")

    with monkeypatch.context() as patch:
        patch.setattr(runner, "save_checkpoint", stop)
        with pytest.raises(RuntimeError, match="job stopped"):
            round_files.train(stopped, plan)
    assert not (stopped / "round_state.json").exists()
    assert read_jsonl(stopped / "updates.jsonl")
    before = _tree(stopped)
    assert {"checkpoints", "run.json", "updates.jsonl"} <= before.keys()
    with pytest.raises(FileExistsError, match="GRPO restore targets already exist"):
        restore(stopped)
    assert _tree(stopped) == before


@dataclasses.dataclass
class _ReferencePolicyRun:
    """Observations from CPU stand-ins for the vLLM rollout and LoRA policy."""

    kl_values: Iterator[float]
    # False makes every group's rewards tie, so a round has no active update.
    distinct: bool = True
    rollout_weights: list[bytes] = dataclasses.field(default_factory=list)
    reference_and_policy: list[tuple[float, float, bool]] = dataclasses.field(
        default_factory=list
    )
    optimizer_start: list[tuple[int, int, float]] = dataclasses.field(
        default_factory=list
    )


def _install_reference_policy(
    monkeypatch: pytest.MonkeyPatch, kl_values: Iterable[float]
) -> _ReferencePolicyRun:
    """Replace the model with one scalar LoRA weight and record each round's inputs."""
    run = _ReferencePolicyRun(iter(kl_values))
    adapter_file = Path(ADAPTER_WEIGHTS).name
    base_llm = sys.modules["vllm"].LLM

    class DistinctCompletions(base_llm):  # type: ignore[misc, valid-type]
        def chat(self, messages: list[Any], **kwargs: Any) -> list[Any]:
            if "lora_request" in kwargs:
                adapter = Path(kwargs["lora_request"][2])
                run.rollout_weights.append((adapter / adapter_file).read_bytes())
            requests: list[Any] = super().chat(messages, **kwargs)
            if run.distinct and "tools" not in kwargs:
                for request in requests:
                    request.outputs[-1] = SimpleNamespace(
                        text="unfinished", token_ids=[3], finish_reason="length"
                    )
            return requests

    class Policy(nn.Module):
        def __init__(self, resume: Path | None) -> None:
            super().__init__()
            value = (
                1.0 if resume is None else float((resume / ADAPTER_WEIGHTS).read_text())
            )
            self.weight = nn.Parameter(torch.tensor(value))
            self.label = "default"
            self.reference_weight: float | None = None

        def save_pretrained(self, path: Path, **kwargs: Any) -> None:
            write_json_atomic(path / "adapter_config.json", {"r": 1})
            (path / adapter_file).write_text(str(self.weight.item()))

        @contextlib.contextmanager
        def disable_adapter(self) -> Any:
            self.label = "base"
            try:
                yield
            finally:
                self.label = "default"

        def load_adapter(
            self, path: Path, adapter_name: str, is_trainable: bool
        ) -> None:
            assert adapter_name == REFERENCE_NAME and not is_trainable
            self.reference_weight = float((path / adapter_file).read_text())

        def set_adapter(self, adapter_name: str, inference_mode: bool = False) -> None:
            assert inference_mode == (adapter_name == REFERENCE_NAME)
            self.label = adapter_name

        def delete_adapter(self, adapter_name: str) -> None:
            assert adapter_name == REFERENCE_NAME and self.label == "default"
            self.reference_weight = None

        def active_weight(self) -> float:
            if self.label == "base":
                return 0.0
            if self.label == REFERENCE_NAME:
                assert self.reference_weight is not None
                return self.reference_weight
            return float(self.weight.item())

    def precompute(
        model: Policy, *args: Any, **kwargs: Any
    ) -> tuple[list[None], list[None]]:
        scope = kwargs["reference_context"]
        with model.disable_adapter() if scope is None else scope():
            reference_weight = model.active_weight()
        run.reference_and_policy.append(
            (reference_weight, model.active_weight(), kwargs["policy_equals_ref"])
        )
        return [None, None], [None, None]

    original_restore = runner.restore_training_state

    def inspect_restore(
        resume: Path, optimizer: Any, scheduler: Any, **kwargs: Any
    ) -> None:
        original_restore(resume, optimizer, scheduler, **kwargs)
        run.optimizer_start.append(
            (
                len(optimizer.state),
                scheduler.last_epoch,
                optimizer.param_groups[0]["lr"],
            )
        )

    def update(model: Policy, rollout: GroupRollout, *args: Any, **kwargs: Any) -> Any:
        model.weight.backward()
        return grpo._summarize_candidates(
            rollout.item.target,
            rollout.candidates,
            loss_sum=0.2,
            kl_sum=next(run.kl_values) * 2,
            clip_count=0,
            active_tokens=2,
            active_groups=1,
            skipped_zero_var_groups=0,
        )

    monkeypatch.setattr(sys.modules["vllm"], "LLM", DistinctCompletions)
    monkeypatch.setattr(
        _CpuMixedAdapter.inputs.tokenizer, "encode", lambda *args, **kwargs: [2]
    )
    monkeypatch.setattr(
        runner,
        "load_rl_model",
        lambda *, resume, **kwargs: (
            Policy(resume),
            ["cpu"],
            {"init_kind": "untrained_base", "base_checkpoint_sha256": None},
        ),
    )
    monkeypatch.setattr(runner, "encode_prompt_video_once", lambda *args: (None, None))
    monkeypatch.setattr(runner, "precompute_group_ref_and_old_logprobs", precompute)
    monkeypatch.setattr(runner, "accumulate_group_gradients", update)
    monkeypatch.setattr(runner, "restore_training_state", inspect_restore)
    return run


def test_reference_reset_at_round_boundaries_and_after_drive_restore(
    round_files: _RoundFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter_file = Path(ADAPTER_WEIGHTS).name
    observed = _install_reference_policy(
        monkeypatch, (1.0, 2.0, 0.06, 0.001, 9.000000001, 0.002, 9.0, 0.3, 0.2)
    )
    rollout_weights = observed.rollout_weights
    reference_and_policy = observed.reference_and_policy
    optimizer_start = observed.optimizer_start
    config = dataclasses.replace(GrpoConfig.load(round_files.config), epochs=4)
    write_json_atomic(round_files.config, config.to_dict())

    run = round_files.root / "legacy"
    plan = round_files.plan(run)
    round_files.rollout(plan)
    legacy_commit, failed_commit = "a" * 40, "b" * 40
    round_files.train(run, plan, commit=legacy_commit)

    write_json_atomic(
        round_files.config,
        dataclasses.replace(config, reference_reset_kl_threshold=9).to_dict(),
    )
    latest_remote_source = run
    remote = "drive:experiments/kl-reset"
    rclone_config = round_files.root / "rclone.conf"
    rclone_config.touch(mode=0o600)
    monkeypatch.setenv("RCLONE_CONFIG", str(rclone_config))
    published: list[str] = []

    def fake_publish(self: RcloneArtifactStore, path: Path) -> None:
        published.append(path.relative_to(self.local_root).as_posix())

    def fake_fetch(self: RcloneArtifactStore, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(latest_remote_source / path.relative_to(self.local_root), path)

    monkeypatch.setattr(RcloneArtifactStore, "publish_file", fake_publish)
    monkeypatch.setattr(RcloneArtifactStore, "fetch_file", fake_fetch)

    plan = round_files.plan(run)
    assert plan["reference_reset"]["reason"] == "legacy_resume"
    round_files.rollout(plan)
    with pytest.raises(ValueError, match="Initial KL after reference reset"):
        round_files.train(run, plan, commit=failed_commit)
    first_state = json.loads((run / "round_state.json").read_bytes())
    assert first_state["completed_rounds"] == 1
    first = Path(first_state["latest_checkpoint"])
    first_saved = torch.load(first / STATE, weights_only=True)
    assert len(first_saved["optimizer"]["state"]) == 1
    # The failed attempt already replaced run.json; a retry must keep the legacy
    # commit and refuse a prefix that does not describe the saved round state.
    legacy_prefix = {
        "commit": legacy_commit,
        "completed_rounds": 1,
        "checkpoint_sha256": first_state["latest_checkpoint_sha256"],
    }
    run_json = run / "run.json"
    replaced_run = run_json.read_bytes()
    assert json.loads(replaced_run)["legacy_prefix"] == legacy_prefix
    write_json_atomic(
        run_json,
        {
            **json.loads(replaced_run),
            "legacy_prefix": {**legacy_prefix, "completed_rounds": 2},
        },
    )
    with pytest.raises(
        ValueError, match="Legacy GRPO prefix completed_rounds mismatch"
    ):
        round_files.train(run, plan)
    run_json.write_bytes(replaced_run)

    round_files.train(run, plan, "--drive-output", remote)
    migrated_run = json.loads(run_json.read_bytes())
    assert migrated_run["commit"] == "c" * 40
    assert migrated_run["legacy_prefix"] == legacy_prefix
    prefix_state = json.loads((run / "round_state.json").read_bytes())
    prefix_checkpoint = Path(prefix_state["latest_checkpoint"])
    saved = torch.load(prefix_checkpoint / STATE, weights_only=True)
    assert [state["step"].item() for state in saved["optimizer"]["state"].values()] == [
        2
    ]
    assert saved["scheduler"]["last_epoch"] == 4
    assert prefix_state[REFERENCE_STATE]["pending_reset"] == {
        "step": 4,
        "round_number": 2,
        "kl_mean": 9.000000001,
    }
    assert (
        optimizer_start[:3]
        == [(0, 2, first_saved["optimizer"]["param_groups"][0]["lr"])] * 3
    )
    assert published[-1] == "round_state.json"
    assert f"epoch-02/{REFERENCE_DIR}/{adapter_file}" in " ".join(published)

    after_trigger = round_files.root / "after-trigger"
    rl_cli.main(
        [
            "meiji-4451",
            "restore",
            "--remote-dir",
            remote,
            "--output",
            str(after_trigger),
        ]
    )
    plan = round_files.plan(after_trigger)
    assert plan["reference_reset"]["trigger"]["step"] == 4
    assert plan["step_start"] == 4
    assert plan["reference"]["adapter_files_sha256"] == plan["adapter_files_sha256"]
    round_files.rollout(plan)
    round_files.train(after_trigger, plan, "--drive-output", remote)
    latest_remote_source = after_trigger
    state = json.loads((after_trigger / "round_state.json").read_bytes())
    assert state[REFERENCE_STATE]["pending_reset"] is None
    assert state[REFERENCE_STATE]["reference"]["source_round"] == 2
    assert optimizer_start[-1] == (0, 4, saved["optimizer"]["param_groups"][0]["lr"])
    ref_weights = (prefix_checkpoint / ADAPTER_WEIGHTS).read_bytes()

    after_reset = round_files.root / "after-reset"
    rl_cli.main(
        ["meiji-4451", "restore", "--remote-dir", remote, "--output", str(after_reset)]
    )
    plan = round_files.plan(after_reset)
    assert plan["reference_reset"] is None
    assert plan["reference"]["adapter_files_sha256"] != plan["adapter_files_sha256"]
    assert plan["step_start"] == 6
    round_files.rollout(plan)
    round_files.train(after_reset, plan)
    assert optimizer_start[-1][:2] == (1, 6)
    assert reference_and_policy[-1] == (
        float(ref_weights),
        float(rollout_weights[-1]),
        False,
    )
    assert reference_and_policy[-2] == (float(ref_weights), float(ref_weights), True)
    final_metrics = read_jsonl(after_reset / ROUND_METRICS)
    assert [row["reference"]["source_round"] for row in final_metrics] == [0, 1, 2, 2]
    assert [row.get("initial_reset_kl") for row in final_metrics] == [
        None,
        0.001,
        0.002,
        None,
    ]
    assert [row["step_end"] for row in final_metrics] == [2, 4, 6, 8]
    assert json.loads((after_reset / "run.json").read_bytes()) == migrated_run


def test_reset_round_without_active_update_defers_the_initial_kl_check(
    round_files: _RoundFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed = _install_reference_policy(monkeypatch, (9.5, 0.5, 0.06, 0.001, 0.4))
    config = dataclasses.replace(
        GrpoConfig.load(round_files.config), epochs=3, reference_reset_kl_threshold=9
    )
    write_json_atomic(round_files.config, config.to_dict())
    run = round_files.root / "deferred-check"

    plan = round_files.plan(run)
    round_files.rollout(plan)
    round_files.train(run, plan)
    first_state = json.loads((run / "round_state.json").read_bytes())
    first_lr = torch.load(
        Path(first_state["latest_checkpoint"]) / STATE, weights_only=True
    )["optimizer"]["param_groups"][0]["lr"]
    reference_weight = float(
        (Path(first_state["latest_adapter"]) / Path(ADAPTER_WEIGHTS).name).read_text()
    )

    # The reset round's rollouts all tie, so it has no update to measure KL with.
    plan = round_files.plan(run)
    reset = plan["reference_reset"]
    assert reset == {
        "round_number": 2,
        "reason": "kl_threshold",
        "trigger": {"round_number": 1, "step": 1, "kl_mean": 9.5},
    }
    observed.distinct = False
    round_files.rollout(plan)
    round_files.train(run, plan)
    reset_state = json.loads((run / "round_state.json").read_bytes())
    assert reset_state["completed_rounds"] == 2
    assert reset_state[REFERENCE_STATE] == {
        "reference": plan["reference"],
        "pending_reset": None,
        "last_reset": reset,
        "unverified_reset": reset,
    }
    assert observed.optimizer_start[-1] == (0, 2, first_lr)
    saved = torch.load(
        Path(reset_state["latest_checkpoint"]) / STATE, weights_only=True
    )
    assert saved["optimizer"]["state"] == {}
    assert saved["scheduler"]["last_epoch"] == 4

    plan = round_files.plan(run)
    assert plan["reference_reset"] is None
    assert plan["reference"]["source_round"] == 1
    observed.distinct = True
    round_files.rollout(plan)
    with pytest.raises(
        ValueError, match="Initial KL after reference reset in round 2 at step 5"
    ):
        round_files.train(run, plan)
    assert json.loads((run / "round_state.json").read_bytes()) == reset_state

    round_files.train(run, plan)
    # The frozen reference and the untouched policy both hold round 1's LoRA,
    # and the Adam state cleared at the reset is still empty when loaded.
    assert observed.reference_and_policy[-1] == (
        reference_weight,
        reference_weight,
        False,
    )
    assert observed.optimizer_start[-1] == (
        0,
        4,
        saved["optimizer"]["param_groups"][0]["lr"],
    )
    state = json.loads((run / "round_state.json").read_bytes())
    assert state[REFERENCE_STATE] == {
        "reference": plan["reference"],
        "pending_reset": None,
        "last_reset": reset,
    }
    metrics = read_jsonl(run / ROUND_METRICS)
    assert [
        (
            row["optimizer_steps"],
            row["kl_mean"],
            row["reference_reset"],
            row["initial_reset_kl"],
        )
        for row in metrics
    ] == [(2, 5.0, None, None), (0, None, reset, None), (2, 0.2005, None, 0.001)]
