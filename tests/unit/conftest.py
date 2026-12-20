"""Use the checkout itself as the repository root during each Unit."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def standalone_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep DATA policy and containment checks active. Restore Git discovery
    # before an Integration or E2E test can run in this same pytest process.
    from src.utils.configuration import local_storage

    def repository(checkout: Path) -> Path:
        return checkout

    monkeypatch.setattr(local_storage, "_standard_repository", repository)
