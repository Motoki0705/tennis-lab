from __future__ import annotations

import pytest

from src.tasks.annotation.configuration import (
    configure,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from tests.support.tasks.annotation_configuration import Example
from tests.support.tasks.annotation_configuration import example as example


def test_production_code_pin_is_checked_before_any_configuration_write(
    example: Example,
) -> None:
    production = AnnotationLayout(
        example.layout.repository,
        example.layout.repository / "outputs/chat_annotation",
        "production",
    )
    data = example.configuration.model_copy(
        update={
            "plan": example.configuration.plan.model_copy(
                update={"annotation_root": str(production.root)}
            )
        }
    )
    with pytest.raises(ValueError, match="frozen commit/diff"):
        configure(production, data)
    assert not production.root.exists()
