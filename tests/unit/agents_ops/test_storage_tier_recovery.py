"""Only a torn tail is repairable. Corruption inside the journal must stop recovery."""

from importlib import import_module
from pathlib import Path

import pytest

from tests.support.agents_ops.storage_tier import OPS


def test_journal_only_allows_a_truncated_last_record(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    journals = import_module("storage_tier.journals")

    complete = b'{"event":"claimed"}\n'
    torn = b'{"event":"remov'
    path = Path("audit.jsonl")
    assert journals.valid_prefix(complete + torn, path) == len(complete)
    with pytest.raises(journals.StorageError, match="corrupt interior"):
        journals.valid_prefix(complete + torn + b"\n" + complete, path)
