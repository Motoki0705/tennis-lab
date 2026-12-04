"""Materialize the fixed M4 chat tensors once on the CPU."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any

from safetensors.torch import load, save
from torch.utils.data import DataLoader, Dataset

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.sft.adapters import ChatTokens, EncodedChat, ModelAdapter
from src.tasks.event_vlm.sft.chat import Example, prepare_chat
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

from .bundle import load_train_release, training_rows

_REVISION = MODEL_SPECS["M4"].revision


def _processor_versions() -> dict[str, str]:
    return {
        name: version(name)
        for name in ("transformers", "huggingface-hub", "tokenizers", "numpy", "av")
    }


@dataclass(frozen=True)
class PreparedExample:
    candidate_id: str
    sha256: str
    bytes: int
    tokens: ChatTokens


def _example_path(root: Path, index: int) -> Path:
    return root / f"{index:06d}.safetensors"


class _Encoder(Dataset[PreparedExample]):
    def __init__(
        self,
        release: Release,
        rows: list[Example],
        cache: Path,
        output: Path,
        max_length: int,
    ) -> None:
        self.release = release
        self.rows = rows
        self.cache = cache
        self.output = output
        self.max_length = max_length
        self.adapter: ModelAdapter | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> PreparedExample:
        if self.adapter is None:
            self.adapter = ModelAdapter.load("M4", self.cache)
        row = self.rows[index]
        chat = prepare_chat(row, "a1", for_training=True)
        encoded = self.adapter.encode(
            chat,
            self.release.media_root(row, for_training=True),
            max_length=self.max_length,
        )
        payload = save(
            {name: tensor.contiguous() for name, tensor in encoded.batch.items()}
        )
        _example_path(self.output, index).write_bytes(payload)
        return PreparedExample(
            encoded.candidate_id,
            hashlib.sha256(payload).hexdigest(),
            len(payload),
            encoded.tokens,
        )


def prepare_inputs(
    data_root: Path,
    manifest_sha256: str,
    cache: Path,
    output: Path,
    *,
    max_length: int,
    workers: int,
) -> dict[str, Any]:
    if workers < 0 or max_length < 1:
        raise ValueError("Expected nonnegative workers and a positive token limit")
    if output.exists():
        raise FileExistsError(output)
    started = monotonic()
    release = load_train_release(data_root, manifest_sha256)
    rows = training_rows(release)
    adapter = ModelAdapter.load("M4", cache)
    pad_id = adapter.inputs.tokenizer.pad_token_id
    if type(pad_id) is not int or not 1 <= max_length <= adapter.inputs.context_length:
        raise ValueError(
            "M4 preprocessing requires a padding token and a usable context cap"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "input"
        stage.mkdir(mode=0o700)
        encoder = _Encoder(release, rows, cache, stage, max_length)
        loader = DataLoader(
            encoder,
            batch_size=None,
            num_workers=workers,
            multiprocessing_context="spawn" if workers else None,
        )
        entries: list[PreparedExample] = list(loader)
        if [entry.candidate_id for entry in entries] != [
            row.candidate.candidate_id for row in rows
        ]:
            raise ValueError(
                "Prepared chats do not cover the published train rows in order"
            )
        manifest = stage / "manifest.json"
        write_json_atomic(
            manifest,
            {
                "schema_version": 1,
                "train_manifest_sha256": manifest_sha256,
                "model_revision": _REVISION,
                "variant": "a1",
                "processor_versions": _processor_versions(),
                "context_length": adapter.inputs.context_length,
                "pad_token_id": pad_id,
                "max_length": max_length,
                "examples": [asdict(entry) for entry in entries],
            },
        )
        receipt = {
            "manifest_sha256": sha256_file(manifest),
            "examples": len(entries),
            "bytes": sum(entry.bytes for entry in entries),
            "tokens": sum(entry.tokens.total for entry in entries),
            "visual_tokens": sum(entry.tokens.video for entry in entries),
            "supervised_tokens": sum(entry.tokens.output for entry in entries),
            "max_tokens": max(entry.tokens.total for entry in entries),
            "elapsed_seconds": monotonic() - started,
        }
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
    ) -> None:
        manifest = read_pinned_json(root / "manifest.json", sha256)
        if (
            manifest["schema_version"] != 1
            or manifest["train_manifest_sha256"] != train_sha256
            or manifest["model_revision"] != _REVISION
            or manifest["variant"] != "a1"
            or manifest["max_length"] != max_length
            or manifest["processor_versions"] != _processor_versions()
        ):
            raise ValueError(
                "Prepared inputs do not match the train release and processor"
            )
        self.root = root
        self.context_length: int = manifest["context_length"]
        self.pad_token_id: int = manifest["pad_token_id"]
        self.entries = [
            PreparedExample(
                row["candidate_id"],
                row["sha256"],
                row["bytes"],
                ChatTokens(**row["tokens"]),
            )
            for row in manifest["examples"]
        ]
        if [row.candidate_id for row in self.entries] != candidate_ids:
            raise ValueError("Prepared input order differs from the train release")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> EncodedChat:
        entry = self.entries[index]
        payload = _example_path(self.root, index).read_bytes()
        if (
            len(payload) != entry.bytes
            or hashlib.sha256(payload).hexdigest() != entry.sha256
        ):
            raise ValueError(
                f"Prepared tensor SHA-256 mismatch for {entry.candidate_id}"
            )
        return EncodedChat(
            entry.candidate_id,
            _REVISION,
            self.context_length,
            load(payload),
            entry.tokens,
        )
