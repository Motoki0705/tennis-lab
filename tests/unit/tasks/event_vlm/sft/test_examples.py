import json
import re
import tarfile
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.inputs import InputSettings
from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    FrameClock,
    GroundTruth,
    Split,
    TargetView,
    UpstreamPeak,
    Window,
    WindowView,
)
from src.tasks.event_vlm.serving.registry import Registry
from src.tasks.event_vlm.sft import INPUT_PINS, V4_VERSION, VERSION
from src.tasks.event_vlm.sft.adapters import ChatTokens, EncodedChat, ModelAdapter
from src.tasks.event_vlm.sft.chat import Example, make_example, prepare_chat
from src.tasks.event_vlm.sft.isolation import ClipOrigin, check_isolation
from src.tasks.event_vlm.sft.release import SCHEMA, Release
from src.tasks.event_vlm.sft.training import bundle, prepared, text
from src.tasks.event_vlm.sources import SourceSpan
from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS, VlmInputs
from src.tasks.event_vlm.web_events import SPLIT_USES
from src.utils.io import write_json_atomic, write_jsonl


def _example(split: Split = "train", *, has_truth: bool = True) -> Example:
    clip = f"video/clip_{split}"
    candidate = Candidate(
        clip_id=clip,
        candidate_id=f"{clip}/upstream_pred/11-shot",
        split=split,
        source="upstream_pred",
        original_frame=11,
        original_fps=(20, 1),
        camera_views=(TargetView(camera_id="cam0", pts=111, time_base=(1, 20)),),
        upstream=UpstreamPeak(kind="shot", score=0.8),
        match="misclassified" if has_truth else "fp",
        ground_truth=(
            GroundTruth(
                event_id="e001",
                original_frame=11,
                kind="bounce",
                subtype="bounce",
                annotation_status="certain",
            )
            if has_truth
            else None
        ),
        score_clip_outcome="fp",
        annotation_coverage=True,
    )
    window = Window(
        candidate_id=candidate.candidate_id,
        clip_id=clip,
        split=split,
        original_fps=(20, 1),
        clip_frames=31,
        source_start=0,
        source_stop=31,
        target_frame=11,
        camera_views=(
            WindowView(
                camera_id="cam0",
                source=Asset(path=f"{clip}/cam0.mp4", sha256="e" * 64),
                video=Asset(path=f"{clip}/window.mp4", sha256="f" * 64),
                size=(80, 48),
                source_clock=FrameClock(time_base=(1, 20), first_pts=100, pts_step=1),
                window_clock=FrameClock(time_base=(1, 20), first_pts=0, pts_step=1),
            ),
        ),
    )
    return make_example(candidate, window)


def test_serving_adds_a_dataset_version_and_lists_only_its_pinned_split(
    tmp_path: Path,
) -> None:
    release = tmp_path / "fixture-v2"
    examples = release / "val/examples.jsonl"
    examples.parent.mkdir(parents=True)
    write_jsonl(examples, [_example("val").model_dump(mode="json")])
    manifest = release / "manifest.json"

    def publish() -> None:
        write_json_atomic(
            manifest,
            {
                "version": "fixture-v2",
                "schema_version": SCHEMA,
                "partitions": {
                    "val": {
                        "use": SPLIT_USES["val"],
                        "examples": {
                            "path": "val/examples.jsonl",
                            "sha256": sha256_file(examples),
                        },
                    }
                },
            },
        )

    def register() -> Registry:
        registry = Registry.model_validate(
            {
                "schema_version": 1,
                "models": [],
                "datasets": [
                    {
                        "dataset_id": "a1-fixture-v2",
                        "kind": "a1",
                        "version": "fixture-v2",
                        "manifest": {
                            "path": "fixture-v2/manifest.json",
                            "sha256": sha256_file(manifest),
                        },
                        "splits": ["val"],
                    }
                ],
            }
        )
        path = tmp_path / "registry.json"
        registry.save(path)
        return Registry.load(path)

    publish()
    registry = register()
    (sample,) = registry.list_samples("a1-fixture-v2", "val", data_root=tmp_path)
    assert sample.sample_id == "video/clip_val/upstream_pred/11-shot"
    resolved = registry.resolve_sample(
        "a1-fixture-v2", "val", sample.sample_id, data_root=tmp_path
    ).record
    assert isinstance(resolved, Example)
    assert resolved.label.subtype == "bounce"
    write_jsonl(examples, [_example("test").model_dump(mode="json")])
    with pytest.raises(ValueError, match="SHA-256"):
        registry.list_samples("a1-fixture-v2", "val", data_root=tmp_path)
    publish()
    with pytest.raises(ValueError, match="outside its declared val"):
        register().list_samples("a1-fixture-v2", "val", data_root=tmp_path)


def test_a1_keeps_the_reference_label_and_puts_only_optional_kind_in_prompt() -> None:
    row = _example()
    settings = InputSettings(
        before_s=0.5, after_s=0.5, sample_fps=(4, 1), camera_ids=("cam0",)
    )
    plain = prepare_chat(row, "a1", for_training=True, settings=settings)
    hinted = prepare_chat(
        row, "a1", for_training=True, settings=settings, show_upstream_kind=True
    )
    assert "0.500000 s from the first displayed frame (sample 3 of 5)" in plain.question
    assert "upstream detector" not in plain.question
    assert hinted.question.endswith("The upstream detector proposed shot.")
    assert hinted.assistant_text == plain.assistant_text
    assert json.loads(plain.assistant_text or "") == {
        "status": "resolved",
        "kind": "bounce",
        "subtype": "bounce",
    }
    with pytest.raises(ValueError, match="adopted pilot teacher"):
        prepare_chat(row, "a2", for_training=True, settings=settings)


def test_unverified_fp_is_unresolved_and_eval_chat_has_no_answer() -> None:
    row = _example("test", has_truth=False)
    assert row.label.status == "unresolved"
    assert row.unresolved_reason == "no_event_not_verified"
    settings = InputSettings(
        before_s=0.5, after_s=0.5, sample_fps=(4, 1), camera_ids=("cam0",)
    )
    chat = prepare_chat(row, "a1", for_training=False, settings=settings)
    assert chat.assistant_text is None
    assert [turn["role"] for turn in chat.messages()] == ["user"]
    with pytest.raises(ValueError, match="Training input requires the train split"):
        prepare_chat(row, "a1", for_training=True, settings=settings)


def test_training_loader_opens_only_train_and_rejects_a_mispartitioned_row(
    tmp_path: Path,
) -> None:
    train = _example()
    held_out = _example("test")
    path = tmp_path / "train" / "examples.jsonl"

    def load(row: Example) -> Release:
        write_jsonl(path, [row.model_dump(mode="json")])
        manifest = tmp_path / "manifest.json"
        write_json_atomic(
            manifest,
            {
                "schema_version": SCHEMA,
                "version": VERSION,
                "inputs": INPUT_PINS,
                "partitions": {
                    "train": {
                        "use": SPLIT_USES["train"],
                        "examples": {
                            "path": "train/examples.jsonl",
                            "sha256": sha256_file(path),
                        },
                    },
                    "test": {"use": SPLIT_USES["test"], "examples": None},
                },
            },
        )
        return Release.load(tmp_path, tmp_path, sha256_file(manifest))

    assert load(train).training("a1") == [train]
    assert load(train).training("a2") == []
    with pytest.raises(ValueError, match="outside its declared train partition"):
        load(held_out).training("a1")


def test_bundle_transports_only_the_verified_train_partition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "data"
    train = _example()
    view = train.window.camera_views[0]
    video = source / V4_VERSION / view.video.path
    video.parent.mkdir(parents=True)
    video.write_bytes(b"the verified train media")
    updated_view = view.model_copy(
        update={"video": view.video.model_copy(update={"sha256": sha256_file(video)})}
    )
    train = train.model_copy(
        update={
            "window": train.window.model_copy(update={"camera_views": (updated_view,)})
        }
    )
    examples = source / VERSION / "train/examples.jsonl"
    write_jsonl(examples, [train.model_dump(mode="json")])
    manifest = source / VERSION / "manifest.json"
    write_json_atomic(
        manifest,
        {
            "schema_version": SCHEMA,
            "version": VERSION,
            "inputs": INPUT_PINS,
            "partitions": {
                "train": {
                    "use": SPLIT_USES["train"],
                    "examples": {
                        "path": "train/examples.jsonl",
                        "sha256": sha256_file(examples),
                    },
                },
                "val": {},
                "test": {},
            },
        },
    )
    write_json_atomic(source / VERSION / "test/sentinel.json", {"never": "transport"})
    monkeypatch.setattr(bundle, "SOURCE_SHA256", sha256_file(manifest))
    monkeypatch.setattr(bundle, "TRAIN_COUNT", 1)
    output = tmp_path / "upload"
    receipt = bundle.pack_train(source, output)
    archive = output / "bundle/train.tar"
    with tarfile.open(archive) as handle:
        assert set(handle.getnames()) == {
            f"{VERSION}/manifest.json",
            f"{VERSION}/train/examples.jsonl",
            video.relative_to(source).as_posix(),
        }
    extracted = tmp_path / "extracted"
    bundle.unpack_train(
        archive,
        extracted,
        str(receipt["archive_sha256"]),
        str(receipt["train_manifest_sha256"]),
    )
    assert (
        extracted / video.relative_to(source)
    ).read_bytes() == b"the verified train media"
    assert bundle.load_train_release(
        extracted, str(receipt["train_manifest_sha256"])
    ).training("a1") == [train]

    video.write_bytes(b"replaced")
    failed = tmp_path / "failed"
    with pytest.raises(ValueError, match="SHA-256"):
        bundle.pack_train(source, failed)
    assert not failed.exists()


def test_prepared_train_tensors_round_trip_without_reencoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _example()
    release = SimpleNamespace(media_root=lambda example, *, for_training: tmp_path)
    encoded = EncodedChat(
        row.candidate.candidate_id,
        "test",
        32,
        {
            "input_ids": torch.tensor([[17, 21, 9]]),
            "labels": torch.tensor([[-100, 21, 9]]),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
            "mm_token_type_ids": torch.tensor([[2, 0, 0]]),
            "pixel_values_videos": torch.tensor([[0.125, -0.5]]),
            "video_grid_thw": torch.tensor([[1, 2, 2]]),
        },
        ChatTokens(3, 0, 1, 0, 2),
    )
    calls = []

    def encode(chat: object, media_root: Path, *, max_length: int) -> EncodedChat:
        calls.append(media_root)
        assert max_length == 32
        return encoded

    fake_adapter = SimpleNamespace(
        encode=encode,
        inputs=SimpleNamespace(
            context_length=32, tokenizer=SimpleNamespace(pad_token_id=7)
        ),
    )
    monkeypatch.setattr(prepared, "load_train_release", lambda root, sha: release)
    monkeypatch.setattr(prepared, "training_rows", lambda release: [row])
    monkeypatch.setattr(
        prepared, "prepare_chat", lambda row, variant, *, for_training: object()
    )

    def load_m2(model: str, cache: Path) -> SimpleNamespace:
        assert model == "M2" and cache == tmp_path
        return fake_adapter

    monkeypatch.setattr(prepared.ModelAdapter, "load", load_m2)

    output = tmp_path / "prepared"
    receipt = prepared.prepare_inputs(
        tmp_path, "a" * 64, tmp_path, output, max_length=32, workers=0, model="M2"
    )
    params = (
        output,
        receipt["manifest_sha256"],
        "a" * 64,
        [row.candidate.candidate_id],
        32,
    )
    with pytest.raises(ValueError, match="M4 processor"):
        prepared.PreparedInputs(*params, model="M4")
    dataset = prepared.PreparedInputs(*params, model="M2")
    replay = dataset[0]
    assert replay.model_revision == "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    assert calls == [tmp_path]
    assert dataset.pad_token_id == 7 and replay.tokens == ChatTokens(3, 0, 1, 0, 2)
    torch.testing.assert_close(replay.batch, encoded.batch, atol=0, rtol=0)
    path = output / "vision" / "000000.safetensors"
    assert set(load_file(path)) == {"pixel_values_videos", "video_grid_thw"}
    assert set(load_file(output / "json" / path.name)) == {
        "input_ids",
        "attention_mask",
        "mm_token_type_ids",
        "labels",
    }
    payload = path.read_bytes()
    path.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        dataset[0]


def test_reuse_combined_cache_and_supervise_only_the_new_assistant_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _example()
    candidate_id = row.candidate.candidate_id
    chat = replace(
        prepare_chat(
            row,
            "a1",
            for_training=True,
            settings=InputSettings(
                before_s=0.5, after_s=0.5, sample_fps=(4, 1), camera_ids=("cam0",)
            ),
        ),
        assistant_text="A",
    )
    controls = {
        "<|im_start|>": 1,
        "<video>": 2,
        "<eos>": 3,
        "<tool_call>": 4,
        "</tool_call>": 5,
    }

    class Tokenizer:
        eos_token = "<eos>"
        eos_token_id = 3
        pad_token_id = 0
        all_special_ids = list(controls.values())
        added_tokens_decoder: dict[int, str] = {}

        def convert_tokens_to_ids(self, token: str) -> int:
            return controls[token]

        def __call__(
            self, value: str, *, add_special_tokens: bool, return_offsets_mapping: bool
        ) -> dict[str, object]:
            assert not add_special_tokens and return_offsets_mapping
            pieces = list(re.finditer(r"<[^>]+>|.", value, flags=re.DOTALL))
            return {
                "input_ids": [controls.get(m[0], ord(m[0][0])) for m in pieces],
                "attention_mask": [1] * len(pieces),
                "offset_mapping": [m.span() for m in pieces],
            }

    def template(
        messages: list[dict[str, object]], *, add_generation_prompt: bool, **_: object
    ) -> str:
        prompt = "<video>Q\n"
        return (
            prompt
            if add_generation_prompt
            else prompt + f"{messages[-1]['content']}<eos>\n"
        )

    tokenizer = Tokenizer()
    processor = SimpleNamespace(
        tokenizer=tokenizer,
        video_token="<video>",
        video_processor=SimpleNamespace(merge_size=1),
        apply_chat_template=template,
        replace_video_token=lambda *_: "<video><video>",
        get_text_with_replacements=lambda prompts, *, videos_replacements: (
            [prompts[0].replace("<video>", videos_replacements[0])],
            None,
        ),
        create_mm_token_type_ids=lambda rows: [
            [2 if token == 2 else 0 for token in rows[0]]
        ],
    )
    inputs = VlmInputs(
        MODEL_SPECS["M4"],
        processor,
        {
            "video_token_id": 2,
            "image_token_id": 8,
            "text_config": {"max_position_embeddings": 128, "eos_token_id": 7},
        },
    )
    monkeypatch.setattr(prepared, "load_train_release", lambda *_: object())
    monkeypatch.setattr(prepared, "training_rows", lambda *_: [row])
    monkeypatch.setattr(prepared, "prepare_chat", lambda *_, **__: chat)
    monkeypatch.setattr(prepared.ModelAdapter, "load", lambda *_: ModelAdapter(inputs))

    legacy = tmp_path / "combined"
    legacy.mkdir()
    file = legacy / "000000.safetensors"
    batch = {
        "input_ids": torch.tensor([[2, 2, 81, 10, 65, 3, 10]]),
        "attention_mask": torch.ones(1, 7, dtype=torch.long),
        "labels": torch.tensor([[-100, -100, -100, -100, 65, 3, -100]]),
        "mm_token_type_ids": torch.tensor([[2, 2, 0, 0, 0, 0, 0]]),
        "pixel_values_videos": torch.tensor([[0.125], [-0.5]]),
        "video_grid_thw": torch.tensor([[2, 1, 1]]),
    }
    save_file(batch, file)
    train_sha256 = "a" * 64
    write_json_atomic(
        legacy / "manifest.json",
        {
            **prepared._identity(train_sha256, "M4"),
            "schema_version": 1,
            "context_length": 128,
            "max_length": 128,
            "pad_token_id": 0,
            "examples": [
                {
                    "candidate_id": candidate_id,
                    "sha256": sha256_file(file),
                    "bytes": file.stat().st_size,
                    "tokens": asdict(ChatTokens(7, 0, 2, 3, 2)),
                }
            ],
        },
    )
    root = tmp_path / "split"
    receipt = prepared.prepare_inputs(
        tmp_path,
        train_sha256,
        tmp_path,
        root,
        max_length=128,
        workers=0,
        reuse_combined=(legacy, sha256_file(legacy / "manifest.json")),
    )
    dataset = prepared.PreparedInputs(
        root,
        receipt["manifest_sha256"],
        train_sha256,
        [candidate_id],
        128,
    )
    torch.testing.assert_close(dataset[0].batch, batch, rtol=0, atol=0)
    assert receipt["json_examples_verified"] == 1

    pixels = root / "vision" / file.name
    before = sha256_file(pixels)
    moved = pixels.rename(tmp_path / "untouched.safetensors")
    tool_prompt = "<video>schema submit_contact\nassistant\n"
    call = "<tool_call>submit_contact A</tool_call><eos>"
    tool_receipt = prepared.prepare_text_inputs(
        tmp_path,
        train_sha256,
        tmp_path,
        root,
        receipt["vision_manifest_sha256"],
        max_length=128,
        answer_format="tool_call",
        render=lambda *_: text.RenderedChat(tool_prompt, call, "\n"),
    )
    moved.rename(pixels)
    assert sha256_file(pixels) == before
    assert tool_receipt["vision_manifest_sha256"] == receipt["vision_manifest_sha256"]
    tool_data = prepared.PreparedInputs(
        root,
        tool_receipt["manifest_sha256"],
        train_sha256,
        [candidate_id],
        128,
        answer_format="tool_call",
    )[0].batch
    target_ids = [4, *map(ord, "submit_contact A"), 5, 3]
    ids = tool_data["input_ids"][0].tolist()
    labels = tool_data["labels"][0].tolist()
    assert labels == [-100] * (len(ids) - len(target_ids) - 1) + target_ids + [-100]
    assert ids[-len(target_ids) - 1 :] == target_ids + [ord("\n")]


def test_isolation_rejects_original_recording_aliases_and_web_split_overlap() -> None:
    with pytest.raises(ValueError, match="original recording bytes"):
        check_isolation(
            {},
            {
                "meiji": ClipOrigin("train", ("a" * 64,)),
                "web": ClipOrigin("test", ("a" * 64,), youtube_id="youtube"),
            },
            set(),
        )
    with pytest.raises(ValueError, match="YouTube recording crosses splits"):
        check_isolation(
            {},
            {
                "web1": ClipOrigin("train", ("a" * 64,), youtube_id="youtube"),
                "web2": ClipOrigin("val", ("b" * 64,), youtube_id="youtube"),
            },
            set(),
        )


def test_isolation_checks_source_spans_and_duplicate_media_independently() -> None:
    train = _example()
    val = _example("val")
    train_id, val_id = train.candidate.clip_id, val.candidate.clip_id
    origin_train = ClipOrigin(
        "train", ("a" * 64,), (SourceSpan("match/cam0", train_id, "train", 0, 31),)
    )
    overlaps = ClipOrigin(
        "val", ("a" * 64,), (SourceSpan("match/cam0", val_id, "val", 30, 61),)
    )
    with pytest.raises(ValueError, match="Physical source frames overlap"):
        check_isolation({}, {train_id: origin_train, val_id: overlaps}, set())
    touches = ClipOrigin(
        "val", ("a" * 64,), (SourceSpan("match/cam0", val_id, "val", 31, 62),)
    )
    with pytest.raises(ValueError, match="Identical clip or window bytes cross splits"):
        check_isolation(
            {"train": [train], "val": [val]},
            {train_id: origin_train, val_id: touches},
            set(),
        )
