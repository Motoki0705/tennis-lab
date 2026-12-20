"""Exercise fixed input pins, budget reservation, and persisted retention."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from scripts.analysis import curate_domain_corpus
from src.tasks.event_vlm.domain_corpus import curation_jobs
from src.tasks.event_vlm.domain_corpus.curation_release import reusable_source_ids
from src.utils.io import load_json, write_json_atomic


@pytest.mark.parametrize(
    "missing", ["source-version", "selection-sha256", "collection-manifest-sha256"]
)
def test_cli_requires_collection_version_and_both_hashes(
    monkeypatch: pytest.MonkeyPatch,
    missing: str,
) -> None:
    args = ["curate", "prepare", "--plan", "unused.json"]
    for flag in ("source-version", "selection-sha256", "collection-manifest-sha256"):
        if flag != missing:
            args.extend((f"--{flag}", "value"))
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        curate_domain_corpus.main()
    assert exc.value.code == 2


def test_input_pin_must_also_exist_in_plan(tmp_path: Path) -> None:
    plan = tmp_path / "plan.json"
    write_json_atomic(plan, {"source_version": "v2", "selection_sha256": "a" * 64})
    with pytest.raises(ValueError, match="same collection version and both SHA-256"):
        curate_domain_corpus._prepare(
            tmp_path,
            plan,
            source_version="v2",
            selection_sha256="a" * 64,
            collection_manifest_sha256="b" * 64,
        )


def test_reuse_requires_extraction_hash_and_unchanged_train_group() -> None:
    assignments = {
        "stable": {"group_id": "stable", "split": "train"},
        "edited": {"group_id": "edited", "split": "train"},
        "moved": {"group_id": "shared", "split": "train"},
        "companion": {"group_id": "shared", "split": "train"},
    }
    clean = {key: {"collection_clean_sha256": key} for key in assignments}
    old = {"clean_sources": clean, "assignments": assignments}
    new = {
        "clean_sources": clean | {"edited": {"collection_clean_sha256": "changed"}},
        "assignments": assignments
        | {"moved": {"group_id": "retired", "split": "test"}},
    }
    assert reusable_source_ids(old, new) == {"stable"}


@pytest.mark.parametrize("estimate, expected_calls", [(2, 0), (1, 2)])
def test_parallel_budget_reservation_and_last_wave_overrun(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    estimate: int,
    expected_calls: int,
) -> None:
    # With three input tokens left, two reservations of two cannot start.
    # If the estimates are one each, actual use of two each exceeds the cap.
    monkeypatch.setattr(
        curation_jobs,
        "_LIMITS",
        dict.fromkeys(
            ("input_tokens", "uncached_input_tokens", "output_tokens"),
            10,
        ),
    )
    usage = [7]
    started: list[str] = []

    def worker(
        _project: Path, work: Path, batch: str, role: str, *, retry: bool
    ) -> Path:
        started.append(batch)
        dest = work / "runs" / batch / f"{role}-01"
        dest.mkdir(parents=True)
        (dest / "final.md").write_text("{}")
        usage.append(2)
        return dest

    monkeypatch.setattr(curation_jobs, "_worker", worker)
    monkeypatch.setattr(curation_jobs, "_completed_attempt", lambda *args: None)
    monkeypatch.setattr(
        curation_jobs,
        "cost_receipts",
        lambda work: {
            "token_totals": {
                "input_tokens": sum(usage),
                "uncached_input_tokens": 0,
                "output_tokens": 0,
            },
        },
    )
    for name in ("one", "two"):
        (tmp_path / f"packet-{name}.json").write_text("{}")
    reservation = {
        "input_tokens": estimate,
        "uncached_input_tokens": 1,
        "output_tokens": 1,
    }
    with pytest.raises(RuntimeError, match="token limit"):
        curation_jobs.run_batches(
            tmp_path,
            tmp_path,
            ["one", "two"],
            parallel=2,
            retry=False,
            reservations={"author": reservation, "review": reservation},
        )
    status = load_json(tmp_path / "budget-status.json")
    assert len(started) == expected_calls
    assert status["status"] == "limit_reached"
    assert status["observed"]["input_tokens"] == (11 if expected_calls else 7)
    assert status["reservation"]["input_tokens"] == (0 if expected_calls else 4)
