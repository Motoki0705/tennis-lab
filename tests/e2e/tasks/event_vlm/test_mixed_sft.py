from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import av
import pytest

from src.tasks.event_vlm.db_qa import __main__ as db_cli
from src.tasks.event_vlm.db_qa import sha256_file_stream
from src.tasks.event_vlm.db_qa.bundle import (
    load_bundled_video_payloads,
    pack_db_qa_media_bundle,
)
from src.tasks.event_vlm.db_qa.schema import (
    SplitName,
)
from src.tasks.event_vlm.evaluation import model_files
from src.tasks.event_vlm.sft import __main__ as sft_cli
from src.tasks.event_vlm.sft.training import bundle as a1_bundle
from src.tasks.event_vlm.sft.training.prepared import processor_versions
from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS
from src.utils.io import write_json_atomic
from tests.support.tasks.event_sft import (
    _FAKE_SHA,
    _make_db_qa_record,
    _model_snapshot,
    _prepare_args,
    _write_a1_release,
    _write_color_mp4,
    _write_qa_records,
)


def _db_eval_args(qa_path: Path, bundle: Path, cache: Path, output: Path) -> list[str]:
    return [
        "eval-vllm",
        "--records",
        str(qa_path),
        "--bundle",
        str(bundle),
        "--bundle-sha256",
        sha256_file_stream(bundle / "manifest.json"),
        "--cache",
        str(cache),
        "--output",
        str(output),
    ]


def test_pack_bundle_seeks_from_the_nonzero_presentation_start(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    video = raw / "cam0.mp4"
    _write_color_mp4(video, [(30 + 6 * i, 40, 180) for i in range(30)], first_pts=10)
    with av.open(str(video)) as container:
        frames = list(container.decode(video=0))
    assert frames[0].time == pytest.approx(1.0)
    assert frames[10].time == pytest.approx(2.0)
    assert frames[20].time == pytest.approx(3.0)

    rec = _make_db_qa_record(cameras=1)
    origin = rec.window.camera_origins["cam0"].model_copy(
        update={"source_frame_start": 18, "source_frame_end": 27}
    )
    record = rec.model_copy(
        update={
            "window": rec.window.model_copy(
                update={
                    "camera_origins": {"cam0": origin},
                    "camera_physical_frame_spans": {"cam0": (18, 28)},
                }
            )
        }
    )
    qa_path = tmp_path / "train.jsonl"
    _write_qa_records(qa_path, [record])
    bundle = tmp_path / "bundle"
    assert (
        db_cli.main(
            [
                "pack-bundle",
                "--records",
                str(qa_path),
                "--raw-video-dir",
                str(raw),
                "--output",
                str(bundle),
            ]
        )
        == 0
    )
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    (payload,) = load_bundled_video_payloads(record, bundle, manifest)
    selected_red = float(payload.frames[0, :, :, 0].mean())
    assert payload.indices == (0, 3, 6)
    assert selected_red == pytest.approx(
        float(frames[20].to_ndarray(format="rgb24")[..., 0].mean()), abs=4
    )
    assert (
        abs(selected_red - float(frames[10].to_ndarray(format="rgb24")[..., 0].mean()))
        > 50
    )
    short_origin = origin.model_copy(update={"source_frame_end": 19})
    short_window = record.window.model_copy(
        update={"camera_origins": {"cam0": short_origin}}
    )
    short_clip = record.model_copy(update={"window": short_window})
    with pytest.raises(ValueError, match="outside the requested clip window"):
        pack_db_qa_media_bundle([short_clip], raw, tmp_path / "outside")
    assert not (tmp_path / "outside").exists()


@pytest.mark.parametrize("split", ("train", "val"))
@pytest.mark.parametrize("mismatch", ("frame", "split"))
def test_public_readers_reject_a_different_pinned_bundle(
    tmp_path: Path, split: SplitName, mismatch: str
) -> None:
    requested = _make_db_qa_record(cameras=1, split=split)
    if mismatch == "split":
        packed = requested.model_copy(
            update={"split": "val" if split == "train" else "train"}
        )
    else:
        packed = requested.model_copy(
            update={
                "window": requested.window.model_copy(
                    update={
                        "sample_frames": (3, 5, 8),
                        "sample_relative_sec": (0.3, 0.5, 0.8),
                    }
                )
            }
        )
    raw = tmp_path / "raw"
    _write_color_mp4(raw / "cam0.mp4", [(50, 100, 150)] * 12)
    bundle = tmp_path / "bundle"
    pack_db_qa_media_bundle([packed], raw, bundle, allowed_splits=(packed.split,))
    qa_path = tmp_path / "requested.jsonl"
    _write_qa_records(qa_path, [requested])
    output = tmp_path / "output"
    match = "frame contract mismatch" if mismatch == "frame" else "split mismatch"
    with pytest.raises(ValueError, match=match):
        if split == "train":
            sft_cli.main(
                _prepare_args(tmp_path, _FAKE_SHA, qa_path, bundle, tmp_path, output)
            )
        else:
            db_cli.main(_db_eval_args(qa_path, bundle, tmp_path, output))
    assert not output.exists()


def test_bundle_rejects_old_contract_and_cross_version_qa_repeats(
    tmp_path: Path,
) -> None:
    rec = _make_db_qa_record(cameras=1)
    raw = tmp_path / "raw"
    _write_color_mp4(raw / "cam0.mp4", [(50, 100, 150)] * 12)
    bundle = tmp_path / "bundle"
    manifest = pack_db_qa_media_bundle([rec], raw, bundle)
    with pytest.raises(ValueError, match="Repack with pack-bundle"):
        load_bundled_video_payloads(
            rec, bundle, {"schema_version": "event_vlm.db_qa_media_bundle.v1"}
        )

    qa_path = tmp_path / "train.jsonl"
    output = tmp_path / "output"
    _write_qa_records(
        qa_path, [rec, rec.model_copy(update={"question": "Another question."})]
    )
    with pytest.raises(ValueError, match="Conflicting DB QA records"):
        sft_cli.main(
            _prepare_args(tmp_path, _FAKE_SHA, qa_path, bundle, tmp_path, output)
        )

    different_answer = rec.answer.model_copy(
        update={"value": {"status": "resolved", "kind": "bounce", "subtype": "bounce"}}
    )
    _write_qa_records(qa_path, [rec.model_copy(update={"answer": different_answer})])
    with pytest.raises(ValueError, match="record SHA-256 mismatch"):
        sft_cli.main(
            _prepare_args(tmp_path, _FAKE_SHA, qa_path, bundle, tmp_path, output)
        )
    assert manifest["unique_variants"] == 1 and not output.exists()


@pytest.fixture
def one_train_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, Path, Path]:
    _, a1_sha = _write_a1_release(tmp_path, "train")
    monkeypatch.setattr(a1_bundle, "TRAIN_COUNT", 1)
    raw = tmp_path / "raw"
    _write_color_mp4(raw / "cam0.mp4", [(50, 100, 150)] * 12)
    record = _make_db_qa_record(cameras=1)
    qa_path = tmp_path / "train.jsonl"
    _write_qa_records(qa_path, [record])
    bundle = tmp_path / "bundle"
    pack_db_qa_media_bundle([record], raw, bundle)
    return a1_sha, qa_path, bundle


@pytest.mark.parametrize(
    ("folder", "field", "value"),
    (
        ("tool_call", "schema_version", "m4_a1.text.v1"),
        ("tool_call", "model", "M4"),
        ("tool_call", "model_revision", MODEL_SPECS["M4"].revision),
        ("tool_call", "answer_format", "json"),
        ("tool_call", "enable_thinking", True),
        ("tool_call", "max_length", 4096),
        ("vision", "processor_versions", {"transformers": "different"}),
        ("vision", "train_manifest_sha256", "b" * 64),
        ("tool_call", "dataset_sha256", "b" * 64),
    ),
)
def test_web_reuse_validates_both_source_manifests_before_processing(
    tmp_path: Path,
    one_train_bundle: tuple[str, Path, Path],
    folder: str,
    field: str,
    value: Any,
) -> None:
    a1_sha, qa_path, bundle = one_train_bundle
    root = tmp_path / "web-cache"
    identity = {
        "model_revision": MODEL_SPECS["M2"].revision,
        "variant": "a1",
        "processor_versions": processor_versions(),
        "train_manifest_sha256": a1_sha,
    }
    vision = root / "vision" / "manifest.json"
    write_json_atomic(
        vision,
        {
            **identity,
            "schema_version": "m2_a1.vision.v1",
            "examples": [
                {
                    "candidate_id": "web/train/10",
                    "sha256": _FAKE_SHA,
                    "bytes": 7,
                    "video_grid_thw": [[1, 2, 2]],
                }
            ],
            **({field: value} if folder == "vision" else {}),
        },
    )
    text = root / "tool_call" / "manifest.json"
    write_json_atomic(
        text,
        {
            **identity,
            "schema_version": "m2_a1.text.v1",
            "answer_format": "tool_call",
            "max_length": 8192,
            "context_length": 262144,
            "pad_token_id": 0,
            "vision_manifest_sha256": sha256_file_stream(vision),
            "examples": [
                {
                    "candidate_id": "web/train/10",
                    "sha256": _FAKE_SHA,
                    "bytes": 7,
                    "tokens": {
                        "total": 4,
                        "image": 0,
                        "video": 1,
                        "text": 1,
                        "output": 2,
                    },
                }
            ],
            **({field: value} if folder == "tool_call" else {}),
        },
    )
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=field):
        sft_cli.main(
            [
                *_prepare_args(tmp_path, a1_sha, qa_path, bundle, tmp_path, output),
                "--prepared-inputs",
                str(root),
                "--prepared-sha256",
                sha256_file_stream(text),
            ]
        )
    assert not output.exists()


def test_db_qa_vllm_rejects_unpinned_and_cross_model_weights(tmp_path: Path) -> None:
    cache = tmp_path / "hf"
    snapshot = _model_snapshot(cache)
    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "config.json").write_bytes((snapshot / "config.json").read_bytes())
    weights = merged / "model.safetensors"
    weights.write_bytes(b"the original checkpoint weights")

    output = tmp_path / "output"
    raw = tmp_path / "raw"
    _write_color_mp4(raw / "cam0.mp4", [(50, 100, 150)] * 12)
    record = _make_db_qa_record(cameras=1, split="val")
    val_path = tmp_path / "val.jsonl"
    _write_qa_records(val_path, [record])
    bundle = tmp_path / "bundle"
    pack_db_qa_media_bundle([record], raw, bundle, allowed_splits=("val",))
    args = _db_eval_args(val_path, bundle, cache, output)
    args += ["--checkpoint", str(merged)]
    with pytest.raises(ValueError, match="missing base model metadata"):
        db_cli.main(args)

    expected = model_files.directory_files_sha256(merged)
    assert (
        model_files.model_source(
            snapshot, merged, model="M2", expected_model_files_sha256=expected
        )
        == merged
    )
    weights.write_bytes(b"different checkpoint weights")
    with pytest.raises(ValueError, match="model files SHA-256 mismatch"):
        db_cli.main([*args, "--expected-model-files-sha256", expected])

    other = MODEL_SPECS["M4"]
    write_json_atomic(
        merged / model_files.MERGED_CHECKPOINT_METADATA,
        {
            "schema_version": 1,
            "base_model": other.repo_id,
            "base_revision": other.revision,
        },
    )
    with pytest.raises(ValueError, match="base model or revision differs"):
        db_cli.main(
            [
                *args,
                "--expected-model-files-sha256",
                model_files.directory_files_sha256(merged),
            ]
        )
    assert not output.exists()
