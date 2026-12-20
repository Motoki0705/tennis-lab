"""Task inspection extensions preserve the shared routes and asset boundary."""

from pathlib import Path

import pytest

from src.tasks.base.visualization.review.web import create_review_app
from tests.support.tasks.base.visualization.review.web_extensions_fixtures import (
    Service,
)


@pytest.mark.parametrize(
    "name", ["app.js", "../inspection.js", 'evil".js', "index.html"]
)
def test_reserved_or_unsafe_extension_names_are_rejected(
    tmp_path: Path, name: str
) -> None:
    asset = tmp_path / "extension.js"
    asset.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid or reserved"):
        create_review_app(
            Service(), title="Test", task="test", extra_static={name: asset}
        )


def test_undeclared_extension_is_rejected() -> None:
    with pytest.raises(ValueError, match="not declared"):
        create_review_app(
            Service(), title="Test", task="test", extra_modules=("missing.js",)
        )
