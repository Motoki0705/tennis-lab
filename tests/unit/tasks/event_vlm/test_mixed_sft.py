"""Unit tests for DB QA media bundling and mixed SFT prepared inputs."""

from __future__ import annotations

import json
import os
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from huggingface_hub.constants import HF_HUB_CACHE
from PIL import Image

from src.tasks.event_vlm.contact_tool import parse_contact_tool
from src.tasks.event_vlm.db_qa import sha256_file_stream
from src.tasks.event_vlm.db_qa.bundle import (
    load_bundled_video_payloads,
    pack_db_qa_media_bundle,
    repack_pinned_v1_train_bundle,
    validate_bundle_records,
)
from src.tasks.event_vlm.db_qa.schema import (
    AnswerSpec,
)
from src.tasks.event_vlm.sft import __main__ as sft_cli
from src.tasks.event_vlm.sft.adapters import ChatTokens, ModelAdapter
from src.tasks.event_vlm.sft.training import bundle as a1_bundle
from src.tasks.event_vlm.sft.training.config import TrainingConfig
from src.tasks.event_vlm.sft.training.mixed import MixedPreparedInputs
from src.tasks.event_vlm.sft.training.prepared import _write_tensors, processor_versions
from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS
from src.utils.io import write_json_atomic
from tests.support.tasks.event_sft import (
    _FAKE_SHA,
    _make_db_qa_record,
    _prepare_args,
    _write_a1_release,
    _write_color_mp4,
    _write_qa_records,
)


def test_repack_pinned_v1_train_bundle_preserves_jpeg_bytes(tmp_path: Path) -> None:
    record = _make_db_qa_record(cameras=1)
    bundle = tmp_path / "v1"
    bundle.mkdir()
    frames = []
    for color in ((210, 12, 55), (45, 85, 120), (31, 220, 7)):
        buffer = BytesIO()
        Image.new("RGB", (16, 16), color).save(buffer, format="JPEG")
        frames.append(buffer.getvalue())
    payload = bundle / "video.npz"
    np.savez(
        payload,
        fps=np.array(10.0),
        frame_indices=np.array([0, 3, 6]),
        num_videos=np.array(1),
        video_0=np.array(frames, dtype=object),
    )
    manifest = bundle / "manifest.json"
    write_json_atomic(
        manifest,
        {
            "schema_version": "event_vlm.db_qa_media_bundle.v1",
            "allowed_splits": ["train"],
            "unique_variants": 1,
            "jpeg_quality": 92,
            "entries": {
                record.variant_id: {
                    "path": payload.name,
                    "sha256": sha256_file_stream(payload),
                    "bytes": payload.stat().st_size,
                    "layout": "separate",
                    "num_videos": 1,
                    "num_frames": 3,
                    "composed_size": [16, 16],
                    "split": "train",
                },
            },
        },
    )
    destination = tmp_path / "v2"
    manifest_pin = sha256_file_stream(manifest)
    with pytest.raises(ValueError, match="requires train records"):
        repack_pinned_v1_train_bundle(
            [_make_db_qa_record(split="val", cameras=1)],
            bundle,
            manifest_pin,
            destination,
        )
    result = repack_pinned_v1_train_bundle(
        [record, record], bundle, manifest_pin, destination
    )
    validate_bundle_records([record], result)
    assert result["unique_variants"] == 1
    entry = result["entries"][record.variant_id]
    with np.load(destination / entry["path"], allow_pickle=False) as arrays:
        assert arrays["video_0"].tobytes() == b"".join(frames)
        np.testing.assert_array_equal(
            arrays["video_0_offsets"],
            [0, len(frames[0]), len(frames[0] + frames[1]), sum(map(len, frames))],
        )
    (video,) = load_bundled_video_payloads(record, destination, result)
    assert video.indices == (0, 3, 6)


def test_pack_and_load_db_qa_media_bundle_sync_and_tamper_check(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    red = (210, 30, 30)
    blue = (30, 30, 210)
    green = (30, 210, 30)
    _write_color_mp4(raw_dir / "cam0.mp4", [red] * 12)
    _write_color_mp4(raw_dir / "cam1.mp4", [blue] * 10 + [red] * 12)
    _write_color_mp4(raw_dir / "cam2.mp4", [green] * 20 + [red] * 12)
    _write_color_mp4(raw_dir / "cam3.mp4", [blue] * 30 + [red] * 12)
    media_sha = {
        f"cam{i}": sha256_file_stream(raw_dir / f"cam{i}.mp4") for i in range(4)
    }

    recs = [_make_db_qa_record(split="train", media_sha256=media_sha)]
    assert recs

    bundle_dir = tmp_path / "bundle"
    manifest = pack_db_qa_media_bundle(
        recs, raw_dir, bundle_dir, allowed_splits=("train",)
    )
    assert manifest["unique_variants"] == len({r.variant_id for r in recs})

    for rec in recs:
        payloads = load_bundled_video_payloads(rec, bundle_dir, manifest)
        expected_w, expected_h = rec.window.composed_size
        assert payloads[0].frames.shape[1:] == (expected_h, expected_w, 3)
        # All synced cameras decode RED (R > 150, B < 80) despite different offsets!
        assert float(payloads[0].frames[:, :, :, 0].mean()) > 150.0
        assert float(payloads[0].frames[:, :, :, 2].mean()) < 80.0

    # Tampered file must fail SHA-256 verification.
    first_entry = next(iter(manifest["entries"].values()))
    archive_path = bundle_dir / first_entry["path"]
    with np.load(archive_path, allow_pickle=False) as archive:
        assert archive["video_0"].dtype == np.uint8
        offsets = archive["video_0_offsets"]
        assert offsets.dtype == np.int64 and len(offsets) == 4
        assert offsets[0] == 0 and offsets[-1] == len(archive["video_0"])
    archive_path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_bundled_video_payloads(recs[0], bundle_dir, manifest)

    # Test split is strictly rejected.
    with pytest.raises(ValueError, match="test split is strictly forbidden"):
        pack_db_qa_media_bundle(
            recs, raw_dir, tmp_path / "bad_bundle", allowed_splits=("test",)
        )


def test_mixed_prepared_inputs_loader(tmp_path: Path) -> None:
    root = tmp_path / "mixed_cache"
    (root / "vision").mkdir(parents=True)
    (root / "tool_call").mkdir(parents=True)

    v_tensors = {
        "pixel_values_videos": torch.zeros((4, 8), dtype=torch.float32),
        "video_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
    }
    t_tensors = {
        "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
        "mm_token_type_ids": torch.tensor([[0, 0, 0, 0]], dtype=torch.long),
        "labels": torch.tensor([[-100, -100, 3, 4]], dtype=torch.long),
    }
    v_sha, v_bytes = _write_tensors(root / "vision", 0, v_tensors)
    t_sha, t_bytes = _write_tensors(root / "tool_call", 0, t_tensors)

    identity = {
        "schema_version": "m2_mixed_sft.v1",
        "model_revision": MODEL_SPECS["M2"].revision,
        "a1_train_manifest_sha256": _FAKE_SHA,
        "processor_versions": processor_versions(),
    }
    v_manifest_path = root / "vision" / "manifest.json"
    v_manifest_path.write_text(
        json.dumps(
            {
                **identity,
                "examples": [
                    {
                        "candidate_id": "dbqa:00000:test",
                        "sha256": v_sha,
                        "bytes": v_bytes,
                        "video_grid_thw": [[1, 2, 2]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    v_manifest_sha = sha256_file_stream(v_manifest_path)

    t_manifest_path = root / "tool_call" / "manifest.json"
    t_manifest_path.write_text(
        json.dumps(
            {
                **identity,
                "vision_manifest_sha256": v_manifest_sha,
                "answer_format": "tool_call",
                "max_length": 8192,
                "context_length": 262144,
                "pad_token_id": 0,
                "examples": [
                    {
                        "candidate_id": "dbqa:00000:test",
                        "sha256": t_sha,
                        "bytes": t_bytes,
                        "tokens": {
                            "total": 4,
                            "image": 0,
                            "video": 1,
                            "text": 1,
                            "output": 2,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    t_manifest_sha = sha256_file_stream(t_manifest_path)

    ds = MixedPreparedInputs(
        root, t_manifest_sha, 8192, a1_train_manifest_sha256=_FAKE_SHA
    )
    assert len(ds) == 1
    item = ds[0]
    assert item.candidate_id == "dbqa:00000:test"
    assert item.tokens.output == 2
    assert set(item.batch.keys()) == set(v_tensors.keys()) | set(t_tensors.keys())

    cfg = TrainingConfig(
        model="M2",
        rank=1,
        alpha=2,
        dropout=0.0,
        learning_rate=1e-4,
        warmup_ratio=0.0,
        gradient_accumulation=1,
        epochs=1,
        seed=0,
        max_length=8192,
        checkpoint_every_seconds=60,
    )
    config_path = tmp_path / "training.json"
    write_json_atomic(config_path, cfg.model_dump(mode="json"))
    with pytest.raises(ValueError, match="a1_train_manifest_sha256 mismatch"):
        sft_cli.main(
            [
                "train",
                "--mixed",
                "--inputs",
                str(tmp_path),
                "--manifest-sha256",
                "b" * 64,
                "--prepared-inputs",
                str(root),
                "--prepared-sha256",
                t_manifest_sha,
                "--config",
                str(config_path),
                "--cache",
                str(tmp_path),
                "--commit",
                "c" * 40,
                "--output",
                str(tmp_path / "training"),
            ]
        )
    assert not (tmp_path / "training").exists()


def test_eval_vllm_helpers_and_split_guard(tmp_path: Path) -> None:
    from src.tasks.event_vlm.db_qa.eval_vllm import (
        build_vllm_qa_messages,
        extract_contact_tool_answer,
        load_val_records,
    )
    from src.tasks.event_vlm.db_qa.scoring import score_answer
    from src.tasks.event_vlm.vlm_inputs import VideoFrames

    val_rec = _make_db_qa_record(split="val")
    raw = '<tool_call>\n{"name": "submit_contact", "arguments": {"status": "resolved", "kind": "shot", "subtype": "serve_overhead"}}\n</tool_call>'
    assert score_answer(val_rec.answer, extract_contact_tool_answer(raw))[:2] == (
        True,
        False,
    )
    for bad in (
        raw.replace('"submit_contact"', '"different_tool"'),
        f"some text\n{raw}",
        f"{raw}\nsome text",
        f"{raw}\n{raw}",
        raw.replace('"name":', '"name": "other", "name":'),
        json.dumps(val_rec.answer.value),
    ):
        assert score_answer(val_rec.answer, extract_contact_tool_answer(bad))[:2] == (
            False,
            True,
        )
    invalid_label = {"status": "resolved", "kind": "shot", "subtype": "net_fault"}
    invalid_answer = val_rec.answer.model_copy(update={"value": invalid_label})
    assert score_answer(
        invalid_answer,
        extract_contact_tool_answer(raw.replace("serve_overhead", "net_fault")),
    )[:2] == (False, False)

    val_path = tmp_path / "val.jsonl"
    val_path.write_text(val_rec.model_dump_json() + "\n", encoding="utf-8")
    loaded = load_val_records(val_path)
    assert len(loaded) == 1
    assert loaded[0].question_id == val_rec.question_id

    test_rec = val_rec.model_copy(update={"split": "test"})
    bad_path = tmp_path / "bad.jsonl"
    bad_path.write_text(test_rec.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="val"):
        load_val_records(bad_path)

    vf = VideoFrames(
        np.zeros((2, 16, 16, 3), dtype=np.uint8), fps=2.0, frame_indices=(0, 15)
    )
    msgs = build_vllm_qa_messages(val_rec, (vf,))
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"][0]["type"] == "video_url"
    assert msgs[0]["content"][1]["text"] == val_rec.question

    xml_raw = (
        "<tool_call>\n<function=submit_contact>\n"
        "<parameter=status>\nresolved\n</parameter>\n"
        "<parameter=kind>\nshot\n</parameter>\n"
        "<parameter=subtype>\nserve_overhead\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    assert (
        extract_contact_tool_answer(xml_raw)
        == '{"status":"resolved","kind":"shot","subtype":"serve_overhead"}'
    )


def test_pass_at_k_estimator_and_scoring() -> None:
    from src.tasks.event_vlm.evaluation.pass_at_k import score_pass_at_k_rows
    from src.utils.sampling_metrics import compute_pass_at_k

    assert compute_pass_at_k(16, 0, 16) == 0.0
    assert compute_pass_at_k(16, 1, 16) == 1.0
    assert pytest.approx(compute_pass_at_k(16, 8, 1)) == 0.5

    ok_xml = (
        "<tool_call>\n<function=submit_contact>\n"
        "<parameter=status>\nresolved\n</parameter>\n"
        "<parameter=kind>\nshot\n</parameter>\n"
        "<parameter=subtype>\ngroundstroke_forehand\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    wrong_sub_xml = (
        "<tool_call>\n<function=submit_contact>\n"
        "<parameter=status>\nresolved\n</parameter>\n"
        "<parameter=kind>\nshot\n</parameter>\n"
        "<parameter=subtype>\ngroundstroke_backhand\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    rows = [
        {
            "candidate_id": "c1",
            "source": "web_annotation",
            "gt_status": "resolved",
            "gt_kind": "shot",
            "gt_subtype": "groundstroke_forehand",
            "samples": [ok_xml] + [wrong_sub_xml] * 15,
        }
    ]
    report = score_pass_at_k_rows(rows, ks=(1, 4, 16))
    web = report["by_source"]["web_annotation"]
    assert web["kind"]["pass@1"] == 1.0
    assert web["subtype"]["pass@1"] == pytest.approx(1 / 16, abs=1e-5)
    assert web["subtype"]["pass@16"] == 1.0
    assert web["subtype"]["majority_vote"] == 0.0
    invalid = ok_xml.replace("groundstroke_forehand", "net_fault")
    row = {**rows[0], "samples": [invalid, invalid, ok_xml, "missing call"]}
    overall = score_pass_at_k_rows([row], ks=(1, 4))["overall"]
    assert overall["kind"]["pass@1"] == 0.25
    assert overall["subtype"]["pass@1"] == 0.25
    assert overall["kind"]["majority_vote"] == 1.0
    assert overall["parse_error_rate"] == 0.25
    assert overall["invalid_labels"] == 2


def test_db_qa_sampled_metrics_vote_by_valid_typed_answer() -> None:
    from src.tasks.event_vlm.db_qa.scoring import score_sampled_predictions

    contact = _make_db_qa_record(split="val")
    integer = contact.model_copy(
        update={
            "question_id": "integer",
            "question_type": "player_count_in_region",
            "answer": AnswerSpec(answer_type="integer", value=2, answer_bucket="2"),
        }
    )
    report = score_sampled_predictions(
        [contact, integer],
        {
            contact.question_id: [json.dumps(contact.answer.value)] + ["bad"] * 7,
            integer.question_id: [
                '{"answer":2}',
                "3",
                "2",
                '{"answer":3}',
                "3",
                "02",
                "",
                "wrong",
            ],
        },
        n=8,
    )
    assert report["overall"] == {
        "count": 2,
        "n_samples": 8,
        "pass@1": 0.25,
        "majority_vote": 1.0,
        "pass@8": 1.0,
    }
    assert report["by_question_type"][integer.question_type]["pass@1"] == 0.375


@pytest.fixture(scope="module")
def m2_cache() -> Path:
    cache = Path(os.getenv("TENNIS_VLM_HUB_CACHE", HF_HUB_CACHE))
    spec = MODEL_SPECS["M2"]
    snapshot = (
        cache
        / ("models--" + spec.repo_id.replace("/", "--"))
        / "snapshots"
        / spec.revision
    )
    if not (snapshot / "config.json").is_file():
        pytest.skip("Set TENNIS_VLM_HUB_CACHE to the pinned M2 processor cache")
    return cache


@pytest.mark.local_data
def test_fixed_m2_mixed_preprocess_and_loss_mask_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, m2_cache: Path
) -> None:
    _, a1_sha = _write_a1_release(tmp_path, "train")
    monkeypatch.setattr(a1_bundle, "TRAIN_COUNT", 1)
    adapter = ModelAdapter.load("M2", m2_cache, contact_tool=True)
    monkeypatch.setattr(ModelAdapter, "load", lambda *args, **kwargs: adapter)

    web = tmp_path / "web-prepared"
    sft_cli.main(
        [
            "prepare-train",
            "--model",
            "M2",
            "--inputs",
            str(tmp_path),
            "--manifest-sha256",
            a1_sha,
            "--workers",
            "0",
            "--cache",
            str(m2_cache),
            "--output",
            str(web),
        ]
    )
    sft_cli.main(
        [
            "prepare-train-text",
            "--model",
            "M2",
            "--inputs",
            str(tmp_path),
            "--manifest-sha256",
            a1_sha,
            "--cache",
            str(m2_cache),
            "--output",
            str(web),
            "--vision-sha256",
            sha256_file_stream(web / "vision" / "manifest.json"),
        ]
    )

    records = [_make_db_qa_record(cameras=n, cell_size=(96, 64)) for n in (2, 3, 4)]
    records[1] = records[1].model_copy(
        update={
            "question": "How many players were near the net?",
            "question_type": "net_zone_player_count",
            "answer": AnswerSpec(answer_type="integer", value=2, answer_bucket="2"),
        }
    )
    raw = tmp_path / "raw"
    for i in range(4):
        _write_color_mp4(raw / f"cam{i}.mp4", [(60 + 25 * i, 40, 170)] * 40)
    bundle = tmp_path / "bundle"
    pack_db_qa_media_bundle(records, raw, bundle)
    qa_path = tmp_path / "train_balanced.jsonl"
    _write_qa_records(qa_path, [*records, records[2]])

    output = tmp_path / "mixed"
    sft_cli.main(
        [
            *_prepare_args(tmp_path, a1_sha, qa_path, bundle, m2_cache, output),
            "--prepared-inputs",
            str(web),
            "--prepared-sha256",
            sha256_file_stream(web / "tool_call/manifest.json"),
        ]
    )
    manifest_path = output / "tool_call/manifest.json"
    prepared = MixedPreparedInputs(
        output, sha256_file_stream(manifest_path), 8192, a1_train_manifest_sha256=a1_sha
    )
    assert len(prepared) == 5
    assert [entry["layout"] for entry in prepared.manifest["metadata"]] == [
        "separate",
        "separate",
        "horizontal_3",
        "grid_2x2",
        "grid_2x2",
    ]
    assert [entry["source_kind"] for entry in prepared.manifest["metadata"]] == [
        "web_a1",
        *(["db_qa"] * 4),
    ]
    for folder in ("vision", "tool_call"):
        assert (web / folder / "000000.safetensors").read_bytes() == (
            output / folder / "000000.safetensors"
        ).read_bytes()
    expected = (
        (ChatTokens(443, 0, 24, 367, 52), records[0].answer.value),
        (ChatTokens(77, 0, 36, 39, 2), "2"),
        (ChatTokens(449, 0, 48, 349, 52), records[2].answer.value),
    )
    for index, (counts, answer) in enumerate(expected, start=1):
        chat = prepared[index]
        ids, labels = chat.batch["input_ids"][0], chat.batch["labels"][0]
        supervised = labels != -100
        assert chat.tokens == counts
        assert chat.tokens.total == ids.numel() < 8192
        assert chat.tokens.output == int(supervised.sum())
        assert torch.equal(labels[supervised], ids[-chat.tokens.output - 1 : -1])
        assert torch.all(labels[: -chat.tokens.output - 1] == -100)
        assert labels[-2].item() == adapter.inputs.turn_end_token_id() == 248046
        assert labels[-1].item() == -100 and ids[-1].item() == 198
        text = adapter.inputs.tokenizer.decode(
            labels[supervised][:-1].tolist(), skip_special_tokens=False
        )
        assert (
            json.loads(parse_contact_tool(text)) if isinstance(answer, dict) else text
        ) == answer
    assert prepared[3].candidate_id != prepared[4].candidate_id
    torch.testing.assert_close(prepared[3].batch, prepared[4].batch, rtol=0, atol=0)
