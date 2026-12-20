from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tasks.event_vlm.rl.config import GrpoConfig
from src.tasks.event_vlm.rl.rollout_generation import RolloutSampling
from src.tasks.event_vlm.rl_readiness import __main__ as cli
from src.tasks.event_vlm.rl_readiness import (
    manifest,
    profile,
)
from src.tasks.event_vlm.rl_readiness.records import (
    GROUP_SIZE,
    question_ids_sha256,
)
from tests.support.tasks.event_generation import _CFG, _args
from tests.support.tasks.event_generation import inputs as inputs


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
