"""Local recovery of an interrupted eviction, without mounts, CLI or subprocesses."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.support.agents_ops.storage_tier import OPS, Lab, make_lab
from tests.unit.agents_ops.conftest import runtime_dev_home as runtime_dev_home
from tests.unit.agents_ops.conftest import runtime_dev_launch as runtime_dev_launch


@pytest.fixture
def interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Lab, Path, Path, Path]:
    """Model the durable state just after the quarantine rename."""
    monkeypatch.syspath_prepend(str(OPS))
    lab = make_lab(tmp_path)
    path = "data/task/v1"
    (lab.config.mirror / path).mkdir(parents=True)
    source = lab.config.repo / path
    trash = source.with_name(".storage-tier-trash-test")
    trash.mkdir(parents=True)
    (trash / "unique.bin").write_bytes(b"only copy")
    info = trash.stat()
    record = lab.config.state / "transactions/test.json"
    record.parent.mkdir(parents=True)
    record.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "phase": "prepared",
                "unit": path,
                "kind": "dataset",
                "dev": info.st_dev,
                "ino": info.st_ino,
                "quarantine": str(trash.relative_to(lab.config.repo)),
            }
        )
    )
    return lab, source, trash, record


def test_recover_returns_the_original_tree_and_archives_evidence(
    interrupted: tuple[Lab, Path, Path, Path],
) -> None:
    lab, source, trash, record = interrupted
    original = trash.stat()
    evidence = json.loads(record.read_text())
    (result,) = lab.engine.recover()
    assert source.stat().st_ino == original.st_ino
    assert (source / "unique.bin").read_bytes() == b"only copy"
    assert not trash.exists() and not record.exists()
    assert json.loads(Path(result["recovery_plan"]).read_text()) == evidence
    (audit,) = lab.records()
    assert audit["event"] == "deletion_recovery"
    assert audit["transaction"] == record.name
    assert audit["action"] == result["action"] == "restored_after_interruption"
    assert lab.engine.recover() == []


def test_recover_rejects_a_replaced_quarantine(
    interrupted: tuple[Lab, Path, Path, Path],
) -> None:
    lab, source, trash, record = interrupted
    saved = trash.rename(trash.with_name("saved"))
    trash.mkdir()
    (trash / "other.bin").write_bytes(b"other owner")
    evidence = record.read_bytes()
    with pytest.raises(
        lab.filesystem.StorageError, match="quarantine identity changed"
    ):
        lab.engine.recover()
    assert not source.exists() and record.read_bytes() == evidence
    assert (trash / "other.bin").read_bytes() == b"other owner"
    assert (saved / "unique.bin").read_bytes() == b"only copy"


def test_recover_cannot_replace_even_an_empty_successor(
    interrupted: tuple[Lab, Path, Path, Path],
) -> None:
    lab, source, trash, record = interrupted
    source.mkdir()
    successor = source.stat()
    evidence = record.read_bytes()
    with pytest.raises(FileExistsError):
        lab.engine.recover()
    assert source.stat().st_ino == successor.st_ino
    assert (trash / "unique.bin").read_bytes() == b"only copy"
    assert record.read_bytes() == evidence


def test_repair_keeps_the_torn_tail_in_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    lab = make_lab(tmp_path)
    journal = lab.config.state / "removals/test.jsonl"
    journal.parent.mkdir(parents=True)
    complete = b'{"event":"claimed"}\n'
    original = complete + b'{"event":"remov'
    journal.write_bytes(original)
    (result,) = lab.module.journals.inspect_logs(lab.config.state, repair=True)
    assert journal.read_bytes() == complete
    assert Path(result["archive"]).read_bytes() == original
    assert lab.module.journals.inspect_logs(lab.config.state, repair=True) == []
