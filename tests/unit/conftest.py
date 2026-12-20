"""Use the checkout itself as the repository root in CPU-only tests."""

from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def standalone_checkout() -> Iterator[None]:
    # Keep DATA policy, containment and symlink validation active. Real worktree
    # resolution is covered by integration/utils/configuration/test_storage_references.
    from src.utils.configuration import local_storage

    def repository(checkout: Path) -> Path:
        return checkout

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(local_storage, "_standard_repository", repository)
        yield
