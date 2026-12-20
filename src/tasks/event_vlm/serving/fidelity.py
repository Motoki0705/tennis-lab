"""Measure gateway fidelity on frozen validation samples and score 64-row parity."""

from __future__ import annotations

import hashlib
import json
import subprocess
from itertools import zip_longest
from pathlib import Path
from time import monotonic
from typing import Any, Literal

import httpx
from pydantic import Field

from src.tasks.event_vlm.contact_tool import CONTACT_TOOL, thinking_template_options
from src.tasks.event_vlm.db_qa.sft_bridge import build_db_qa_messages
from src.tasks.event_vlm.evaluation.format_comparison import _outcome
from src.tasks.event_vlm.evaluation.inference import _video_chat
from src.tasks.event_vlm.evaluation.runner import (
    EvaluationInputs,
    GpuMemory,
    prepare_eval_prompt,
    validation_rows,
)
from src.tasks.event_vlm.evaluation.scoring import RawPrediction, _parse_row, compare
from src.tasks.event_vlm.evaluation.vllm_video import video_part
from src.tasks.event_vlm.schema import Record, Sha256
from src.tasks.event_vlm.sft.adapters import video_payloads
from src.tasks.event_vlm.sft.chat import Example
from src.utils.io import write_json_atomic

from .engine.launch import DEFAULT_RUNTIME, EngineLease
from .gateway.app import _trace_messages
from .gateway.config import GatewayConfig, build_samples, load_app
from .gateway.engine import load_tokenizer
from .gateway.replay import A1_NODE, BASE_NODE, evaluation_node, pinned_rows
from .gateway.samples import (
    A1_DATASET,
    DB_QA_DATASET,
    A1Release,
    DbQaRelease,
    SampleRef,
    Samples,
)
from .registry import Registry

GOLDEN_SET = Path(__file__).with_name("golden.json")
REFERENCES = {
    "m2-base": (BASE_NODE, "raw.jsonl"),
    "m2-a1-e03": (A1_NODE, "epoch-03/raw.jsonl"),
}


class GoldenSample(SampleRef):
    origin: str
    layout: str
    views: int

    def ref(self) -> SampleRef:
        return SampleRef(
            dataset=self.dataset, split=self.split, sample_id=self.sample_id
        )


class GoldenSet(Record):
    schema_version: Literal[1]
    a1_val_examples_sha256: Sha256
    db_qa_val_sha256: Sha256
    db_qa_val_bundle_sha256: Sha256
    samples: tuple[GoldenSample, ...] = Field(min_length=10, max_length=10)

    def verify(
        self, samples: Samples, *, a1_only: bool = False
    ) -> tuple[GoldenSample, ...]:
        a1 = samples.datasets.get(A1_DATASET)
        if not isinstance(a1, A1Release):
            raise ValueError("The golden set requires the registered A1 release")
        if (
            a1.release.manifest["partitions"]["val"]["examples"]["sha256"]
            != self.a1_val_examples_sha256
        ):
            raise ValueError("Golden set A1 dataset pin does not match")
        if len({item.ref() for item in self.samples}) != 10 or any(
            item.split != "val" for item in self.samples
        ):
            raise ValueError("The golden set must contain ten distinct val samples")
        if a1_only:
            return tuple(item for item in self.samples if item.dataset == A1_DATASET)
        qa = samples.datasets.get(DB_QA_DATASET)
        if not isinstance(qa, DbQaRelease):
            raise ValueError("Use golden-a1 without the registered DB QA release")
        if qa.media_for("val").bundle_sha256 != self.db_qa_val_bundle_sha256:
            raise ValueError(
                "The full golden set requires the pinned DB QA fixed JPEG bundle; use golden-a1 for A1 only"
            )
        if qa.val_sha256 != self.db_qa_val_sha256:
            raise ValueError("Golden set DB QA dataset pin does not match")
        return self.samples


class Measurement(Record):
    schema_version: Literal[1]
    gateway: Path
    output: Path
    models: tuple[str, ...] = Field(min_length=1)
    suite: Literal["golden", "golden-a1", "parity64"]
    vllm_python: Path = DEFAULT_RUNTIME
    references: Path | None = None


def token_difference(expected: list[int], actual: list[int]) -> dict[str, Any]:
    indices = []
    for index, (left, right) in enumerate(zip_longest(expected, actual)):
        if left != right:
            indices.append({"index": index, "evaluation": left, "gateway": right})
    return {
        "evaluation_count": len(expected),
        "gateway_count": len(actual),
        "mismatches": indices,
    }


def _system_text(tokenizer: Any, ids: list[int]) -> str | None:
    start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not ids or ids[0] != start or end not in ids:
        return None
    role, _, content = tokenizer.decode(
        ids[1 : ids.index(end)], skip_special_tokens=False
    ).partition("\n")
    return content if role == "system" else None


def _evaluation_prompt(
    samples: Samples, ref: SampleRef, metadata: dict[str, Any]
) -> dict[str, Any]:
    dataset, row = samples.get(ref)
    settings = metadata["settings"]
    if isinstance(dataset, A1Release):
        assert isinstance(row, Example)
        prompt = prepare_eval_prompt(
            dataset.release,
            row,
            EvaluationInputs(show_upstream_kind=settings["show_upstream_kind"]),
            settings["answer_format"],
        )
        messages = _video_chat(
            prompt.chat, video_payloads(prompt.chat, prompt.media_root)
        )
    else:
        assert not isinstance(row, Example)
        messages = build_db_qa_messages(row)
        videos = iter(dataset.decode(row))
        for message in messages:
            message["content"] = [
                video_part(next(videos)) if part["type"] == "video" else part
                for part in message["content"]
            ]
    return {
        "conversation": messages,
        "tools": [CONTACT_TOOL] if settings["answer_format"] == "tool_call" else None,
        "chat_template_kwargs": thinking_template_options(
            enable_thinking=settings["enable_thinking"], model="M2"
        ),
    }


async def _request(
    client: httpx.AsyncClient,
    lease: EngineLease,
    model: str,
    ref: SampleRef,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": f"/sample {ref.dataset} {ref.split} {ref.sample_id}",
            }
        ],
        "tennis_lab_trace": True,
    }
    if overrides is not None:
        body["tennis_lab"] = overrides
    start = monotonic()
    response = await client.post("/v1/chat/completions", json=body)
    received = monotonic()
    if response.is_error:
        raise ValueError(f"Gateway failed {model}/{ref.sample_id}: {response.text}")
    value: dict[str, Any] = response.json()["tennis_lab"]
    value["gateway_seconds"] = received - start
    value["process_to_response_seconds"] = (
        received - lease.process_started_monotonic
        if lease.process_started_monotonic is not None
        else None
    )
    return value


def _reference_rows(
    config: Measurement, gateway: GatewayConfig, model_id: str
) -> dict[str, RawPrediction]:
    if config.references is None:
        raise ValueError("The suite requires saved evaluation references")
    node_id, artifact = REFERENCES[model_id]
    node = evaluation_node(gateway.knowledge_root, node_id)
    return {
        row.candidate_id: row
        for row in pinned_rows(
            config.references / model_id / "raw.jsonl",
            node.artifacts["sha256"][artifact],
        )
    }


def _compatible(saved: RawPrediction, actual: dict[str, Any]) -> None:
    settings = actual["settings"]
    if (
        actual["input_sha256"] != saved.input_sha256
        or actual["question_sha256"] != saved.question_sha256
        or actual["reference"] != saved.reference.model_dump(mode="json")
        or settings["enable_thinking"] != saved.generation.enable_thinking
        or settings["show_upstream_kind"] != saved.show_upstream_kind
        or settings["answer_format"] != saved.generation.answer_format
        or settings["max_new_tokens"] != saved.generation.max_new_tokens
        or settings["temperature"] != 0
        or saved.generation.do_sample
    ):
        raise ValueError(
            f"Saved evaluation input or conditions differ for {saved.candidate_id}"
        )


async def _parity(
    config: Measurement,
    gateway: GatewayConfig,
    samples: Samples,
    client: httpx.AsyncClient,
    lease: EngineLease,
) -> bool:
    if lease.weight_format not in ("bf16", "lora"):
        raise ValueError("parity64 requires BF16 or shared-base LoRA")
    passed = True
    dataset = samples.datasets[A1_DATASET]
    assert isinstance(dataset, A1Release)
    for model_id in config.models:
        weight_sha = lease.weights[model_id]
        gold = _reference_rows(config, gateway, model_id)
        references: list[RawPrediction] = []
        actual: list[RawPrediction] = []
        first_response_seconds: float | None = None
        for row in validation_rows(dataset.release, "val", 64):
            sample_id = row.candidate.candidate_id
            saved = gold[sample_id]
            if not dataset.matches_replay(saved.dataset_sha256):
                raise ValueError(f"Reference dataset SHA-256 differs for {model_id}")
            response = await _request(
                client, lease, model_id, SampleRef(split="val", sample_id=sample_id)
            )
            _compatible(saved, response)
            if (
                response["weight_format"] != lease.weight_format
                or response["weight_sha256"] != weight_sha
            ):
                raise ValueError(f"Serving engine changed during parity for {model_id}")
            if lease.weight_format == "bf16" and saved.model_files_sha256 != weight_sha:
                raise ValueError(f"Parity model files differ for {model_id}")
            if not actual:
                first_response_seconds = response["process_to_response_seconds"]
            references.append(saved)
            actual.append(
                RawPrediction.model_validate(
                    saved.model_dump()
                    | response["raw"]
                    | {
                        "model_files_sha256": weight_sha,
                        "prepare_seconds": 0.0,
                        "prepare_work_seconds": None,
                        "inference_seconds": response["gateway_seconds"],
                        "batch_size": 1,
                        "peak_vram_mib": None,
                        "peak_vram_unavailable_reason": None,
                    }
                )
            )
        for name, rows in (("reference", references), ("gateway", actual)):
            (config.output / f"{model_id}-{name}-raw.jsonl").write_text(
                "".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8"
            )
        # The LoRA artifact has its own verified identity. Compare the strict
        # outcomes with BF16 while preserving each identity in the saved rows.
        comparable = (
            [row.model_copy(update={"model_files_sha256": None}) for row in actual]
            if lease.weight_format == "lora"
            else actual
        )
        evidence = compare(references, comparable)
        evidence["weight_format"] = lease.weight_format
        evidence["weight_sha256"] = weight_sha
        evidence["process_to_first_response_seconds"] = first_response_seconds
        evidence["mismatches"] = [
            {
                "sample_id": a.candidate_id,
                "reference": _outcome(_parse_row(a)),
                "gateway": _outcome(_parse_row(b)),
            }
            for a, b in zip(references, actual, strict=True)
            if _parse_row(a) != _parse_row(b)
        ]
        write_json_atomic(config.output / f"{model_id}-parity64.json", evidence)
        passed &= evidence["passed"]
    return passed


def _offline_ids(process: subprocess.Popen[str], request: dict[str, Any]) -> list[int]:
    if process.stdin is None or process.stdout is None:
        raise RuntimeError("Offline renderer has no pipe")
    process.stdin.write(json.dumps(request) + "\n")
    process.stdin.flush()
    line = process.stdout.readline()
    if not line:
        raise RuntimeError("Offline renderer did not return expanded token IDs")
    value: list[int] = json.loads(line)
    return value


async def _golden(
    config: Measurement,
    gateway: GatewayConfig,
    samples: Samples,
    client: httpx.AsyncClient,
    lease: EngineLease,
) -> bool:
    golden = GoldenSet.model_validate_json(GOLDEN_SET.read_bytes())
    entries = golden.verify(samples, a1_only=config.suite == "golden-a1")
    tokenizer = load_tokenizer(lease.tokenizer, lease.template_sha256)
    renderer = subprocess.Popen(
        [
            str(config.vllm_python),
            "-m",
            "src.tasks.event_vlm.serving.engine",
            "_offline",
            str(lease.tokenizer),
            str(lease.max_model_len),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    passed = True
    try:
        with GpuMemory() as memory:
            for model_id in config.models:
                rows: list[dict[str, Any]] = []
                first_response_seconds: float | None = None
                references = (
                    _reference_rows(config, gateway, model_id)
                    if config.references is not None and model_id in REFERENCES
                    else {}
                )
                for entry in entries:
                    ref = entry.ref()
                    response = await _request(client, lease, model_id, ref)
                    if not rows:
                        first_response_seconds = response["process_to_response_seconds"]
                    if (response["origin"], response["layout"], response["views"]) != (
                        entry.origin,
                        entry.layout,
                        entry.views,
                    ):
                        raise ValueError(
                            f"Golden record description no longer matches {ref.sample_id}"
                        )
                    reference = _evaluation_prompt(samples, ref, response)
                    expected_ids = _offline_ids(renderer, reference)
                    trace = response.pop("trace")
                    actual_ids = trace["prompt_token_ids"]
                    offline_system = _system_text(tokenizer, expected_ids)
                    gateway_system = _system_text(tokenizer, actual_ids)
                    template_kwargs = dict(trace["chat_template_kwargs"])
                    visible_tools = template_kwargs.pop("tools", None)
                    level_1 = (
                        trace["messages"] == _trace_messages(reference["conversation"])
                        and trace["tools"] == reference["tools"]
                        and visible_tools == reference["tools"]
                        and template_kwargs == reference["chat_template_kwargs"]
                        and gateway_system == offline_system
                    )
                    level_2 = token_difference(expected_ids, actual_ids)
                    passed &= level_1 and not level_2["mismatches"]
                    greedy = response
                    if response["settings"]["temperature"] != 0:
                        greedy = await _request(
                            client,
                            lease,
                            model_id,
                            ref,
                            {"temperature": 0, "top_p": 1, "top_k": 0},
                        )
                        greedy.pop("trace")
                    strict = {
                        "prediction": greedy["prediction"],
                        "parse_error_reason": greedy.get("parse_error_reason"),
                    }
                    saved = (
                        references.get(ref.sample_id)
                        if ref.dataset == A1_DATASET
                        else None
                    )
                    level_3 = {
                        "greedy": strict,
                        "condition": greedy["condition"],
                        "raw_text": greedy["raw"]["text"],
                    }
                    if saved is not None:
                        _compatible(saved, greedy)
                        scored = _parse_row(saved)
                        label = (
                            scored.label.model_dump(mode="json")
                            if scored.label
                            else {
                                "status": scored.status,
                                "kind": None,
                                "subtype": None,
                            }
                        )
                        level_3.update(
                            saved_strict_match=strict
                            == {
                                "prediction": label,
                                "parse_error_reason": scored.parse_error_reason,
                            },
                            saved_text_match=saved.text == greedy["raw"]["text"],
                        )
                    rows.append(
                        {
                            "sample": entry.model_dump(),
                            "l0": {
                                "weight_sha256": response["weight_sha256"],
                                "base_sha256": response["base_sha256"],
                                "adapter_sha256": response["adapter_sha256"],
                                "saved_weight_match": saved.model_files_sha256
                                == response["weight_sha256"]
                                if saved
                                else None,
                            },
                            "l1": {
                                "match": level_1,
                                "system": gateway_system,
                                "messages": trace["messages"],
                                "tools": trace["tools"],
                            },
                            "l2": {
                                **level_2,
                                "evaluation_ids_sha256": hashlib.sha256(
                                    json.dumps(expected_ids).encode()
                                ).hexdigest(),
                            },
                            "l3": level_3,
                            "condition": response["condition"],
                            "gateway_seconds": response["gateway_seconds"],
                            "generation_seconds": response["generation_seconds"],
                        }
                    )
                peak, unavailable = memory.observed_peak()
                write_json_atomic(
                    config.output / f"{model_id}-golden.json",
                    {
                        "model_id": model_id,
                        "suite": config.suite,
                        "format": lease.weight_format,
                        "queue_job": lease.queue_job,
                        "profile_sha256": lease.profile_sha256,
                        "template_sha256": lease.template_sha256,
                        "startup_seconds": lease.startup_seconds,
                        "process_to_first_response_seconds": first_response_seconds,
                        "first_request_seconds": rows[0]["gateway_seconds"],
                        "first_generation_seconds": rows[0]["generation_seconds"],
                        "peak_vram_mib": peak,
                        "peak_vram_unavailable_reason": unavailable,
                        "bytes_on_disk": lease.bytes_on_disk,
                        "samples": rows,
                    },
                )
    finally:
        if renderer.stdin is not None:
            renderer.stdin.close()
        try:
            renderer.wait(timeout=5)
        except subprocess.TimeoutExpired:
            renderer.kill()
            renderer.wait(timeout=5)
        if renderer.stdout is not None:
            renderer.stdout.close()
    return passed


async def measure(config: Measurement) -> bool:
    gateway = GatewayConfig.load(config.gateway)
    lease = EngineLease.model_validate_json(gateway.lease.read_bytes())
    config.output.mkdir(parents=True, exist_ok=True)
    samples = build_samples(gateway, Registry.load(gateway.registry))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=load_app(gateway)),
        base_url="http://127.0.0.1",
    ) as client:
        if config.suite == "parity64":
            return await _parity(config, gateway, samples, client, lease)
        return await _golden(config, gateway, samples, client, lease)


def compare_formats(inputs: list[Path]) -> list[dict[str, Any]]:
    reports = [json.loads(path.read_bytes()) for path in inputs]
    bf16 = {
        report["model_id"]: report for report in reports if report["format"] == "bf16"
    }
    result = []
    for report in reports:
        reference = bf16.get(report["model_id"])
        if reference is None:
            raise ValueError(f"Missing BF16 golden evidence for {report['model_id']}")
        rows, baseline = report["samples"], reference["samples"]
        if [row["sample"] for row in rows] != [row["sample"] for row in baseline]:
            raise ValueError("The delivery formats have different golden sample sets")
        result.append(
            {
                **{key: value for key, value in report.items() if key != "samples"},
                "l0_verified": len(rows),
                "l0_exact_bf16_weights": sum(
                    a["l0"]["weight_sha256"] == b["l0"]["weight_sha256"]
                    for a, b in zip(rows, baseline, strict=True)
                ),
                "l1_matches": sum(row["l1"]["match"] for row in rows),
                "l2_matches": sum(not row["l2"]["mismatches"] for row in rows),
                "l3_strict_bf16_matches": sum(
                    a["l3"]["greedy"] == b["l3"]["greedy"]
                    for a, b in zip(rows, baseline, strict=True)
                ),
                "l3_text_bf16_matches": sum(
                    a["l3"]["raw_text"] == b["l3"]["raw_text"]
                    for a, b in zip(rows, baseline, strict=True)
                ),
            }
        )
    return result
