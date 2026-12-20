from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from src.tasks.event_vlm.db_qa import sha256_file_stream
from src.tasks.event_vlm.db_qa.bundle import pack_db_qa_media_bundle
from src.tasks.event_vlm.db_qa.schema import AnswerSpec
from src.tasks.event_vlm.rl import __main__ as rl_cli
from src.tasks.event_vlm.rl import runner
from src.tasks.event_vlm.rl.config import GrpoConfig
from src.tasks.event_vlm.rl.model import resolve_base_model_path
from src.tasks.event_vlm.schema import FrameClock
from src.tasks.event_vlm.sft import V4_VERSION
from src.tasks.event_vlm.sft.adapters import ChatTokens, EncodedChat, ModelAdapter
from src.tasks.event_vlm.sft.chat import Chat, Example, make_example
from src.tasks.event_vlm.sft.training import bundle as a1_bundle
from src.tasks.event_vlm.sft.training.checkpoint import ADAPTER_WEIGHTS
from src.tasks.event_vlm.sft.training.mixed import prepare_mixed_inputs
from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS
from src.utils.io import write_json_atomic, write_jsonl
from tests.support.tasks.event_sft import (
    _make_db_qa_record,
    _model_snapshot,
    _write_a1_release,
    _write_color_mp4,
    _write_qa_records,
)

_CONFIG_PATH = Path("src/tasks/event_vlm/rl/m2-thinking-grpo.json")


def _write_mixed_a1_release(root: Path) -> str:
    release, _ = _write_a1_release(root, "train")
    examples = release / "train" / "examples.jsonl"
    web = Example.model_validate_json(examples.read_bytes())
    camera_ids = ("cam0", "cam1", "cam2", "cam3")
    clock = FrameClock(first_pts=0, pts_step=1024, time_base=(1, 10240))
    views = []
    for i, camera_id in enumerate(camera_ids):
        video = root / V4_VERSION / f"{camera_id}.mp4"
        _write_color_mp4(video, [(40 * i, 50, 100)] * 21)
        asset = {"path": video.name, "sha256": sha256_file_stream(video)}
        views.append(
            {
                "camera_id": camera_id,
                "source": asset,
                "video": asset,
                "size": (16, 16),
                "source_clock": clock,
                "window_clock": clock,
            }
        )
    common = {"candidate_id": "meiji/train/b", "clip_id": "meiji/train"}
    candidate = type(web.candidate).model_validate(
        {
            **web.candidate.model_dump(),
            **common,
            "source": "oracle_gt",
            "camera_views": tuple(
                {
                    "camera_id": camera_id,
                    "pts": clock.pts(10),
                    "time_base": clock.time_base,
                }
                for camera_id in camera_ids
            ),
        }
    )
    window = type(web.window).model_validate(
        {**web.window.model_dump(), **common, "camera_views": tuple(views)}
    )
    meiji = make_example(candidate, window)
    write_jsonl(examples, [row.model_dump(mode="json") for row in (web, meiji)])
    manifest_path = release / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["partitions"]["train"]["examples"]["sha256"] = sha256_file_stream(examples)
    write_json_atomic(manifest_path, manifest)
    manifest_sha256: str = sha256_file_stream(manifest_path)
    return manifest_sha256


class _CpuMixedAdapter:
    @staticmethod
    def batch() -> dict[str, Tensor]:
        return {
            "pixel_values_videos": torch.zeros((4, 8)),
            "video_grid_thw": torch.tensor([[1, 2, 2]]),
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "labels": torch.tensor([[-100, -100, 3, 4]]),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
            "mm_token_type_ids": torch.zeros((1, 4), dtype=torch.long),
        }

    inputs = SimpleNamespace(
        context_length=32768,
        spec=MODEL_SPECS["M2"],
        tokenizer=SimpleNamespace(pad_token_id=0, encode=lambda *args, **kwargs: [1]),
        processor=SimpleNamespace(chat_template="fixture chat template"),
        count_tokens=lambda batch: SimpleNamespace(
            total_tokens=4, image_tokens=0, video_tokens=1, visual_tokens=1
        ),
        encode_chat=lambda *args, **kwargs: _CpuMixedAdapter.batch(),
    )

    def encode(self, chat: Chat, *args: Any, **kwargs: Any) -> EncodedChat:
        return EncodedChat(
            chat.plan.window.candidate_id,
            self.inputs.spec.revision,
            self.inputs.context_length,
            self.batch(),
            ChatTokens(4, 0, 1, 1, 2),
        )


def _install_cpu_round_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers import AutoTokenizer

    class CpuLlm:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def chat(
            self, messages: list[Any], *, sampling_params: Any, **kwargs: Any
        ) -> list[Any]:
            completion = SimpleNamespace(
                text="観察した軌道とプレーヤーの位置を比較。</think>inside_window",
                token_ids=[1, 2],
                finish_reason="stop",
            )
            return [
                SimpleNamespace(outputs=[completion] * sampling_params.n)
                for _ in messages
            ]

    modules: dict[str, dict[str, Any]] = {
        "vllm": {"LLM": CpuLlm, "SamplingParams": SimpleNamespace},
        "vllm.lora.request": {"LoRARequest": lambda *args: args},
        "vllm.multimodal.video": {
            "VIDEO_LOADER_REGISTRY": SimpleNamespace(
                register=lambda name: lambda loader: loader
            )
        },
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    class CpuAdapterModel(nn.Linear):
        def save_pretrained(self, path: Path, **kwargs: Any) -> None:
            write_json_atomic(path / "adapter_config.json", {"r": 1})
            (path / Path(ADAPTER_WEIGHTS).name).write_bytes(b"CPU fixture weights")

    def load_model(
        *, cfg: GrpoConfig, cache_dir: Path, base_checkpoint: Path | None, **kwargs: Any
    ) -> Any:
        _, init = resolve_base_model_path(
            model=cfg.model, cache_dir=cache_dir, base_checkpoint=base_checkpoint
        )
        return CpuAdapterModel(1, 1), ["cpu"], init

    monkeypatch.setattr(
        AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: _CpuMixedAdapter.inputs.tokenizer,
    )
    monkeypatch.setattr(runner, "load_rl_model", load_model)
    monkeypatch.setattr(runner, "linear_kernel_bindings", lambda **kwargs: {})
    monkeypatch.setattr(runner, "version", lambda name: "fixture")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "CPU fixture")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 0)


@dataclasses.dataclass(frozen=True)
class _RoundFiles:
    root: Path
    config: Path
    cache: Path
    base: Path
    a1_sha: str
    prepared: Path
    qa_jsonl: Path
    raw: Path
    bundle: Path

    @property
    def prepared_manifest(self) -> Path:
        return self.prepared / "tool_call" / "manifest.json"

    def common_args(self) -> list[str]:
        return [
            "--config",
            str(self.config),
            "--cache",
            str(self.cache),
            "--inputs",
            str(self.root),
            "--manifest-sha256",
            self.a1_sha,
            "--prepared-inputs",
            str(self.prepared),
            "--prepared-sha256",
            sha256_file_stream(self.prepared_manifest),
            "--db-qa-jsonl",
            str(self.qa_jsonl),
        ]

    def plan(
        self, run: Path, *, base: Path | None = None, bundle: Path | None = None
    ) -> dict[str, Any]:
        bundle = self.bundle if bundle is None else bundle
        rl_cli.main(
            [
                "plan-round",
                *self.common_args(),
                "--output",
                str(run),
                "--db-qa-bundle-sha256",
                sha256_file_stream(bundle / "manifest.json"),
                *(["--base-checkpoint", str(base)] if base is not None else []),
            ]
        )
        plan: dict[str, Any] = json.loads((run / "current_round.json").read_bytes())
        return plan

    def rollout(
        self, plan: dict[str, Any], *extra: str, bundle: Path | None = None
    ) -> None:
        bundle = self.bundle if bundle is None else bundle
        rl_cli.main(
            [
                "rollout-vllm",
                *self.common_args(),
                "--db-qa-bundle",
                str(bundle),
                "--db-qa-bundle-sha256",
                sha256_file_stream(bundle / "manifest.json"),
                "--plan",
                plan["plan_file"],
                "--output",
                plan["round_dir"],
                *extra,
            ]
        )

    def train(
        self,
        run: Path,
        plan: dict[str, Any],
        *extra: str,
        base: Path | None = None,
        commit: str = "c" * 40,
    ) -> None:
        rl_cli.main(
            [
                "train-round",
                *self.common_args(),
                "--output",
                str(run),
                "--plan-file",
                plan["plan_file"],
                "--rollouts",
                plan["rollouts_file"],
                "--commit",
                commit,
                *(["--base-checkpoint", str(base)] if base is not None else []),
                *extra,
            ]
        )


@pytest.fixture
def round_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _RoundFiles:
    a1_sha = _write_mixed_a1_release(tmp_path)
    monkeypatch.setattr(a1_bundle, "TRAIN_COUNT", 2)
    monkeypatch.setattr(
        ModelAdapter, "load", lambda *args, **kwargs: _CpuMixedAdapter()
    )
    _install_cpu_round_backends(monkeypatch)
    raw = tmp_path / "raw"
    for index in range(2):
        _write_color_mp4(raw / f"cam{index}.mp4", [(40, 70 * index, 120)] * 21)
    qa = _make_db_qa_record(cameras=2)
    qa = qa.model_copy(
        update={
            "question": "Was the contact inside the window?",
            "answer": AnswerSpec(
                answer_type="enum", value="inside_window", answer_bucket="inside_window"
            ),
        }
    )
    qa_jsonl = tmp_path / "qa.jsonl"
    _write_qa_records(qa_jsonl, [qa])
    bundle = tmp_path / "bundle"
    pack_db_qa_media_bundle([qa], raw, bundle)

    cache = tmp_path / "hf"
    snapshot = _model_snapshot(cache)
    (snapshot / "model.safetensors").write_bytes(b"base fixture")
    base = tmp_path / "merged"
    write_json_atomic(base / "config.json", {"model_type": "qwen3_5"})
    (base / "model.safetensors").write_bytes(b"merged fixture")
    spec = MODEL_SPECS["M2"]
    write_json_atomic(
        base / "merged_checkpoint.json",
        {
            "schema_version": 1,
            "base_model": spec.repo_id,
            "base_revision": spec.revision,
            "checkpoint_sha256": "a" * 64,
        },
    )
    config = tmp_path / "grpo.json"
    write_json_atomic(
        config,
        dataclasses.asdict(
            dataclasses.replace(
                GrpoConfig.load(_CONFIG_PATH),
                group_size=2,
                ref_mini_batch_size=2,
                log_mini_batch_size=2,
            )
        ),
    )
    prepared = tmp_path / "prepared"
    prepare_mixed_inputs(
        a1_data_root=tmp_path,
        a1_manifest_sha256=a1_sha,
        db_qa_balanced_jsonl=qa_jsonl,
        db_qa_bundle_dir=bundle,
        db_qa_bundle_sha256=sha256_file_stream(bundle / "manifest.json"),
        cache=cache,
        output=prepared,
    )
    return _RoundFiles(
        tmp_path, config, cache, base, a1_sha, prepared, qa_jsonl, raw, bundle
    )
