"""Cache the fixed videos separately from the rendered A1 training text."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any

import torch
from safetensors.torch import load, save
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.sft.adapters import ChatTokens, EncodedChat, ModelAdapter
from src.tasks.event_vlm.sft.chat import Example, prepare_chat
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.vlm_inputs import VlmInputs
from src.utils.inference_benchmark_inputs import read_pinned_bytes, read_pinned_json
from src.utils.io import write_json_atomic

from .bundle import load_train_release, training_rows
from .config import training_model_spec
from .text import AnswerFormat, ChatRenderer, encode_text, render_json_chat

_VISION_KEYS = {"pixel_values_videos", "video_grid_thw"}
_TEXT_KEYS = {"input_ids", "attention_mask", "mm_token_type_ids", "labels"}


@dataclass(frozen=True)
class TensorFile:
    candidate_id: str
    sha256: str
    bytes: int


@dataclass(frozen=True)
class VisionExample(TensorFile):
    video_grid_thw: list[list[int]]


@dataclass(frozen=True)
class PreparedExample(TensorFile):
    tokens: ChatTokens


def _cache_schema(model: str, content: str) -> str:
    return f"{model.lower()}_a1.{content}.v1"


def processor_versions() -> dict[str, str]:
    return {
        name: version(name)
        for name in ("transformers", "huggingface-hub", "tokenizers", "numpy", "av")
    }


def validate_optional_identity(
    manifest: dict[str, Any], model: str, train_sha256: str
) -> None:
    """Check redundant identity fields when a prepared manifest declares them."""
    if "model" in manifest and manifest["model"] not in (
        model,
        training_model_spec(model).repo_id,
    ):
        raise ValueError("Prepared manifest model mismatch")
    if "enable_thinking" in manifest and manifest["enable_thinking"] is not False:
        raise ValueError("Prepared manifest enable_thinking mismatch")
    for key in ("dataset_sha256", "a1_train_manifest_sha256"):
        if key in manifest and manifest[key] != train_sha256:
            raise ValueError(f"Prepared manifest {key} mismatch")


def _identity(train_sha256: str, model: str) -> dict[str, Any]:
    return {
        "train_manifest_sha256": train_sha256,
        "model_revision": training_model_spec(model).revision,
        "variant": "a1",
        "processor_versions": processor_versions(),
    }


def _manifest(
    root: Path,
    sha256: str,
    train_sha256: str,
    candidate_ids: list[str],
    model: str,
    **requirements: Any,
) -> dict[str, Any]:
    manifest: dict[str, Any] = read_pinned_json(root / "manifest.json", sha256)
    identity = {**_identity(train_sha256, model), **requirements}
    mismatches = [key for key, value in identity.items() if manifest.get(key) != value]
    if mismatches:
        raise ValueError(
            f"Prepared inputs do not match the train release and {model} processor: "
            + ", ".join(mismatches)
        )
    validate_optional_identity(manifest, model, train_sha256)
    if [entry["candidate_id"] for entry in manifest["examples"]] != candidate_ids:
        raise ValueError("Prepared input order differs from the train release")
    return manifest


def _text_entries(manifest: dict[str, Any]) -> list[PreparedExample]:
    return [
        PreparedExample(
            row["candidate_id"],
            row["sha256"],
            row["bytes"],
            ChatTokens(**row["tokens"]),
        )
        for row in manifest["examples"]
    ]


def _example_path(root: Path, index: int) -> Path:
    return root / f"{index:06d}.safetensors"


def _read_tensors(root: Path, index: int, entry: TensorFile) -> dict[str, Tensor]:
    payload = read_pinned_bytes(_example_path(root, index), entry.sha256)
    if len(payload) != entry.bytes:
        raise ValueError(f"Prepared tensor size mismatch for {entry.candidate_id}")
    tensors: dict[str, Tensor] = load(payload)
    return tensors


def _write_tensors(
    root: Path, index: int, tensors: dict[str, Tensor]
) -> tuple[str, int]:
    payload = save({name: tensor.contiguous() for name, tensor in tensors.items()})
    _example_path(root, index).write_bytes(payload)
    return hashlib.sha256(payload).hexdigest(), len(payload)


def _pad_id(inputs: VlmInputs, max_length: int) -> int:
    pad_id = inputs.tokenizer.pad_token_id
    if type(pad_id) is not int or not 1 <= max_length <= inputs.context_length:
        raise ValueError(
            "Preprocessing requires a padding token and a usable context cap"
        )
    return pad_id


def _vision_entries(
    root: Path, sha256: str, train_sha256: str, candidate_ids: list[str], model: str
) -> list[VisionExample]:
    manifest = _manifest(
        root,
        sha256,
        train_sha256,
        candidate_ids,
        model,
        schema_version=_cache_schema(model, "vision"),
    )
    return [VisionExample(**entry) for entry in manifest["examples"]]


def _text_path(root: Path, answer_format: AnswerFormat) -> Path:
    if answer_format not in ("json", "tool_call"):
        raise ValueError(f"Unsupported A1 answer format: {answer_format}")
    return root.joinpath(answer_format)


def _save_text_manifest(
    root: Path,
    train_sha256: str,
    vision_sha256: str,
    entries: list[PreparedExample],
    inputs: VlmInputs,
    max_length: int,
    answer_format: AnswerFormat,
    started: float,
    model: str,
) -> dict[str, Any]:
    manifest = root / "manifest.json"
    write_json_atomic(
        manifest,
        {
            **_identity(train_sha256, model),
            "schema_version": _cache_schema(model, "text"),
            "vision_manifest_sha256": vision_sha256,
            "answer_format": answer_format,
            "context_length": inputs.context_length,
            "pad_token_id": _pad_id(inputs, max_length),
            "max_length": max_length,
            "examples": [asdict(entry) for entry in entries],
        },
    )
    return {
        "manifest_sha256": sha256_file(manifest),
        "vision_manifest_sha256": vision_sha256,
        "examples": len(entries),
        "text_bytes": sum(entry.bytes for entry in entries),
        "tokens": sum(entry.tokens.total for entry in entries),
        "visual_tokens": sum(entry.tokens.video for entry in entries),
        "supervised_tokens": sum(entry.tokens.output for entry in entries),
        "max_tokens": max(entry.tokens.total for entry in entries),
        "elapsed_seconds": monotonic() - started,
    }


class _Encoder(Dataset[tuple[VisionExample, PreparedExample]]):
    def __init__(
        self,
        release: Release,
        rows: list[Example],
        cache: Path,
        output: Path,
        max_length: int,
        legacy: tuple[Path, list[PreparedExample]] | None,
        model: str,
    ) -> None:
        self.release = release
        self.rows = rows
        self.cache = cache
        self.output = output
        self.max_length = max_length
        self.legacy = legacy
        self.model = model
        self.adapter: ModelAdapter | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[VisionExample, PreparedExample]:
        if self.adapter is None:
            self.adapter = ModelAdapter.load(self.model, self.cache)
        row = self.rows[index]
        candidate_id = row.candidate.candidate_id
        chat = prepare_chat(row, "a1", for_training=True)
        if self.legacy is None:
            encoded = self.adapter.encode(
                chat,
                self.release.media_root(row, for_training=True),
                max_length=self.max_length,
            )
            batch, tokens = encoded.batch, encoded.tokens
        else:
            root, entries = self.legacy
            entry = entries[index]
            batch, tokens = _read_tensors(root, index, entry), entry.tokens
        if batch.keys() != _VISION_KEYS | _TEXT_KEYS:
            raise ValueError(
                f"Unexpected {self.model} processor tensor fields for {candidate_id}"
            )

        vision = {name: batch[name] for name in _VISION_KEYS}
        text = {name: batch[name] for name in _TEXT_KEYS}
        grid = vision["video_grid_thw"]
        if self.legacy is not None:
            inputs = self.adapter.inputs
            replay, counts = encode_text(
                render_json_chat(row, chat, inputs), chat, inputs, grid, self.max_length
            )
            if counts != tokens or any(
                replay[name].dtype != text[name].dtype
                or not torch.equal(replay[name], text[name])
                for name in _TEXT_KEYS
            ):
                raise ValueError(f"Re-rendered JSON tokens differ for {candidate_id}")

        sha256, size = _write_tensors(self.output / "vision", index, vision)
        visual = VisionExample(candidate_id, sha256, size, grid.tolist())
        sha256, size = _write_tensors(self.output / "json", index, text)
        return visual, PreparedExample(candidate_id, sha256, size, tokens)


def prepare_inputs(
    data_root: Path,
    manifest_sha256: str,
    cache: Path,
    output: Path,
    *,
    max_length: int,
    workers: int,
    model: str = "M4",
    reuse_combined: tuple[Path, str] | None = None,
) -> dict[str, Any]:
    """Materialize JSON and vision caches, optionally splitting verified old tensors."""
    training_model_spec(model)
    if workers < 0:
        raise ValueError("Expected nonnegative workers")
    if output.exists():
        raise FileExistsError(output)
    started = monotonic()
    release = load_train_release(data_root, manifest_sha256)
    rows = training_rows(release)
    candidate_ids = [row.candidate.candidate_id for row in rows]
    inputs = ModelAdapter.load(model, cache).inputs
    pad_id = _pad_id(inputs, max_length)
    legacy = None
    if reuse_combined is not None:
        root, sha256 = reuse_combined
        manifest = _manifest(
            root,
            sha256,
            manifest_sha256,
            candidate_ids,
            model,
            schema_version=1,
            max_length=max_length,
            context_length=inputs.context_length,
            pad_token_id=pad_id,
        )
        legacy = root, _text_entries(manifest)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "inputs"
        for folder in ("vision", "json"):
            (stage / folder).mkdir(parents=True, mode=0o700)
        encoder = _Encoder(release, rows, cache, stage, max_length, legacy, model)
        loader = DataLoader(
            encoder,
            batch_size=None,
            num_workers=workers,
            multiprocessing_context="spawn" if workers else None,
        )
        vision, text = zip(*loader, strict=True)
        if [entry.candidate_id for entry in text] != candidate_ids:
            raise ValueError(
                "Prepared chats do not cover the published train rows in order"
            )
        vision_manifest = stage / "vision" / "manifest.json"
        write_json_atomic(
            vision_manifest,
            {
                **_identity(manifest_sha256, model),
                "schema_version": _cache_schema(model, "vision"),
                "examples": [asdict(entry) for entry in vision],
            },
        )
        receipt = _save_text_manifest(
            stage / "json",
            manifest_sha256,
            sha256_file(vision_manifest),
            list(text),
            inputs,
            max_length,
            "json",
            started,
            model,
        )
        receipt["vision_bytes"] = sum(entry.bytes for entry in vision)
        if reuse_combined is not None:
            receipt["combined_manifest_sha256"] = reuse_combined[1]
            receipt["json_examples_verified"] = len(text)
        write_json_atomic(stage / "json" / "receipt.json", receipt)
        stage.rename(output)
    return receipt


def prepare_text_inputs(
    data_root: Path,
    manifest_sha256: str,
    cache: Path,
    root: Path,
    vision_sha256: str,
    *,
    max_length: int,
    answer_format: AnswerFormat,
    render: ChatRenderer,
    model: str = "M4",
) -> dict[str, Any]:
    """Publish a new chat format from the pinned grids without reading pixels."""
    training_model_spec(model)
    started = monotonic()
    output = _text_path(root, answer_format)
    if output.exists():
        raise FileExistsError(output)
    rows = training_rows(load_train_release(data_root, manifest_sha256))
    vision = _vision_entries(
        root / "vision",
        vision_sha256,
        manifest_sha256,
        [row.candidate.candidate_id for row in rows],
        model,
    )
    inputs = ModelAdapter.load(model, cache).inputs
    _pad_id(inputs, max_length)
    with TemporaryDirectory(dir=root) as temporary:
        stage = Path(temporary) / answer_format
        stage.mkdir(mode=0o700)
        entries = []
        for index, (row, visual) in enumerate(zip(rows, vision, strict=True)):
            chat = prepare_chat(row, "a1", for_training=True)
            batch, tokens = encode_text(
                render(row, chat, inputs),
                chat,
                inputs,
                torch.tensor(visual.video_grid_thw),
                max_length,
            )
            sha256, size = _write_tensors(stage, index, batch)
            entries.append(PreparedExample(visual.candidate_id, sha256, size, tokens))
        receipt = _save_text_manifest(
            stage,
            manifest_sha256,
            vision_sha256,
            entries,
            inputs,
            max_length,
            answer_format,
            started,
            model,
        )
        write_json_atomic(stage / "receipt.json", receipt)
        stage.rename(output)
    return receipt


class PreparedInputs(Dataset[EncodedChat]):
    def __init__(
        self,
        root: Path,
        sha256: str,
        train_sha256: str,
        candidate_ids: list[str],
        max_length: int,
        *,
        model: str = "M4",
        answer_format: AnswerFormat = "json",
    ) -> None:
        self.revision = training_model_spec(model).revision
        self.text = _text_path(root, answer_format)
        manifest = _manifest(
            self.text,
            sha256,
            train_sha256,
            candidate_ids,
            model,
            schema_version=_cache_schema(model, "text"),
            max_length=max_length,
            answer_format=answer_format,
        )
        self.vision = root / "vision"
        self.visual_entries = _vision_entries(
            self.vision,
            manifest["vision_manifest_sha256"],
            train_sha256,
            candidate_ids,
            model,
        )
        self.context_length: int = manifest["context_length"]
        self.pad_token_id: int = manifest["pad_token_id"]
        self.entries = _text_entries(manifest)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> EncodedChat:
        entry = self.entries[index]
        text = _read_tensors(self.text, index, entry)
        vision = _read_tensors(self.vision, index, self.visual_entries[index])
        return EncodedChat(
            entry.candidate_id,
            self.revision,
            self.context_length,
            {**text, **vision},
            entry.tokens,
        )
