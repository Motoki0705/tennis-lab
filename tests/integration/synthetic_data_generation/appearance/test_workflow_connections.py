from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests
from PIL import Image

from src.synthetic_data_generation.appearance.generation import (
    next_request,
    record_result,
)
from src.synthetic_data_generation.appearance.openai_api import (
    generate_next,
)
from tests.support.synthetic_data_generation.appearance.workflow_fixtures import (
    accept_next,
    api_response,
)
from tests.support.synthetic_data_generation.appearance.workflow_fixtures import (
    api_variant as api_variant,
)
from tests.support.synthetic_data_generation.appearance.workflow_fixtures import (
    variant as variant,
)


def test_dimension_mismatch_retained_and_retry_limit_enforced(
    variant: Path, tmp_path: Path
) -> None:
    accept_next(variant, tmp_path)
    for _ in range(3):
        request = next_request(variant)
        assert request is not None
        output = tmp_path / "wrong.png"
        Image.new("RGB", (32, 17)).save(output)
        result = record_result(
            variant,
            request.request_id,
            output,
            accepted=True,
            review_notes="Review cannot override coordinate mismatch",
        )
        assert not result.accepted
        assert (variant / result.raw_path).is_file()
    with pytest.raises(ValueError, match="Retry limit"):
        next_request(variant)
    assert not list((variant / "generation/accepted").iterdir())


def test_api_error_is_redacted_and_requires_explicit_retry(
    api_variant: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    response = requests.Response()
    response.status_code = 401
    response._content = json.dumps(
        {"error": {"message": "Invalid sk-test-never-log"}}
    ).encode()
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: response)
    with pytest.raises(RuntimeError, match="request failed"):
        generate_next(api_variant)
    with pytest.raises(ValueError, match="explicit api_retry"):
        generate_next(api_variant)
    errors = list(api_variant.rglob("api-error.json"))
    assert len(errors) == 1 and "sk-test-never-log" not in errors[0].read_text()
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: api_response())
    result = generate_next(api_variant, retry_failed_request=True)
    assert result["cached"] is False
    assert len(list(api_variant.rglob("api-call-*.json"))) == 2
