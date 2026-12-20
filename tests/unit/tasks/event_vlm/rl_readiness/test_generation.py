from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from src.tasks.event_vlm.db_qa.bundle import (
    decode_bundle_entry,
    load_pinned_val_bundle_entries,
    pack_db_qa_media_bundle,
)
from src.tasks.event_vlm.db_qa.legacy_bundle import read_v1_jpegs
from src.tasks.event_vlm.rl.config import GrpoConfig
from src.tasks.event_vlm.rl.rollout_generation import RolloutSampling
from src.tasks.event_vlm.rl_readiness import __main__ as cli
from src.tasks.event_vlm.rl_readiness import (
    manifest,
    profile,
)
from src.tasks.event_vlm.rl_readiness.manifest import ValInputs
from src.tasks.event_vlm.rl_readiness.records import (
    GROUP_SIZE,
    question_ids_sha256,
)
from src.utils.io import write_json_atomic
from tests.support.tasks.event_generation import _CFG, _args
from tests.support.tasks.event_generation import inputs as inputs
from tests.support.tasks.event_sft import (
    _make_db_qa_record,
    _write_color_mp4,
)


def test_v1_profile_matches_m2_grpo_config() -> None:
    config = GrpoConfig.load(_CFG)
    assert (
        config.model,
        config.enable_thinking,
        config.max_length,
        config.group_size,
    ) == (
        profile.MODEL,
        profile.ENABLE_THINKING,
        profile.MAX_LENGTH,
        GROUP_SIZE,
    )
    assert RolloutSampling.from_config(config) == profile.SAMPLING
    assert profile.SAMPLING.kwargs(n=8, seed=11) == {
        "n": 8,
        "seed": 11,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "min_tokens": 0,
        "max_tokens": 1024,
        "ignore_eos": False,
        "stop": [],
        "stop_token_ids": [],
        "include_stop_str_in_output": False,
        "detokenize": True,
        "skip_special_tokens": False,
        "spaces_between_special_tokens": True,
        "structured_outputs": None,
        "allowed_token_ids": None,
        "logit_bias": None,
        "bad_words": None,
    }


@pytest.mark.parametrize("split", ["train", "test"])
def test_split_guard_runs_before_reading_any_inputs(tmp_path: Path, split: str) -> None:
    with pytest.raises(SystemExit) as error:
        cli.main([*_args(tmp_path), "--split", split])
    assert error.value.code == 2
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="only accepts split='val'"):
        manifest.load_val_inputs(
            dataset=missing,
            inputs_root=missing,
            db_qa_jsonl=missing,
            db_qa_bundle=missing,
            subset="full",
            split=split,
        )


def test_cli_rejects_missing_db_qa_file_before_creating_output(
    tmp_path: Path, inputs: ValInputs, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        cli.main([*_args(tmp_path), "--db-qa-jsonl", str(tmp_path / "missing.jsonl")])
    assert error.value.code == 2
    assert (
        "path does not exist for event_vlm.rl_readiness.db_qa_jsonl"
        in capsys.readouterr().err
    )
    assert not (tmp_path / "run").exists()


def test_pilot_id_lists_are_fixed_and_balance_the_db_qa_types() -> None:
    document = json.loads(manifest.MANIFEST_PATH.read_bytes())
    assert document["question_counts"] == {"a1": 848, "db_qa": 419}
    ids = document["pilot"]["question_ids"]
    assert len(set(ids["a1"])) == 64
    types = [question_id.split(":", 1)[0] for question_id in ids["db_qa"]]
    assert len(set(types)) == 12 and all(types.count(t) == 4 for t in set(types))
    assert document["pilot"]["question_ids_sha256"] == (
        "28ff995d5c7d28951ff79121b3f00c2e706e1d2cdff90d5b55554e47bf4fc6b4"
    )
    assert document["pilot"]["question_ids_sha256"] == question_ids_sha256(
        (task, qid) for task, keys in ids.items() for qid in keys
    )


def test_pinned_val_v1_bundle_uses_the_shared_payload_decoder(tmp_path: Path) -> None:
    record = _make_db_qa_record(split="val", cameras=1)
    raw = tmp_path / "raw"
    _write_color_mp4(raw / "cam0.mp4", [(50, 100, 150)] * 12)
    bundle = tmp_path / "bundle"
    packed = pack_db_qa_media_bundle([record], raw, bundle, allowed_splits=("val",))
    entry = packed["entries"][record.variant_id]
    (expected_video,) = decode_bundle_entry(record, bundle, entry)
    payload = bundle / entry["path"]
    with np.load(payload, allow_pickle=False) as packed_arrays:
        arrays = {
            name: packed_arrays[name] for name in ("fps", "frame_indices", "num_videos")
        }
        jpegs = packed_arrays["video_0"]
        offsets = packed_arrays["video_0_offsets"]
        # Reproduce the v1 writer's object array of individual JPEG byte strings.
        arrays["video_0"] = np.array(
            [
                jpegs[a:b].tobytes()
                for a, b in zip(offsets[:-1], offsets[1:], strict=True)
            ],
            dtype=object,
        )
    np.savez(payload, **arrays)
    raw_payload = payload.read_bytes()
    entry["sha256"] = hashlib.sha256(raw_payload).hexdigest()
    entry["bytes"] = len(raw_payload)
    del entry["record_sha256"], entry["frame_contract_sha256"]
    v1_manifest = {
        **{
            key: packed[key] for key in ("entries", "unique_variants", "allowed_splits")
        },
        "schema_version": "event_vlm.db_qa_media_bundle.v1",
    }
    path = bundle / "manifest.json"
    write_json_atomic(path, v1_manifest)
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    entries = load_pinned_val_bundle_entries(bundle, pin, [record])
    (video,) = decode_bundle_entry(
        record, bundle, entries[record.variant_id], legacy_v1=True
    )
    assert video.fps == 10 and video.indices == (0, 3, 6)
    assert video.frames.shape == (3, 16, 16, 3)
    np.testing.assert_array_equal(video.frames, expected_video.frames)

    entries[record.variant_id]["num_frames"] = 4
    write_json_atomic(path, {**v1_manifest, "entries": entries})
    with pytest.raises(ValueError, match="SHA-256"):
        load_pinned_val_bundle_entries(bundle, pin, [record])
    with pytest.raises(ValueError, match="bundle video metadata differs"):
        load_pinned_val_bundle_entries(
            bundle, hashlib.sha256(path.read_bytes()).hexdigest(), [record]
        )


def test_v1_jpeg_arrays_reject_data_after_the_canonical_frame_list() -> None:
    stream = io.BytesIO()
    frame = b"\xff\xd8example\xff\xd9"
    np.save(stream, np.array([frame], dtype=object))
    with pytest.raises(ValueError, match="Unexpected DB QA v1 JPEG array encoding"):
        read_v1_jpegs(io.BytesIO(stream.getvalue() + b"unexpected trailing bytes"), 1)
