from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from src.synthetic_data_generation.scripts import generate_court_scale


def test_render_passes_all_validated_requests_and_publishes_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    requests = [output / f"request-{i}.json" for i in range(2)]
    for path in requests:
        path.write_text('{"renderer": {"schema": "fixture_renderer_v1"}}')
    backend = object()
    consumed = []

    def renderer(root, *, fingerprint, batch_size):
        assert root == output
        assert fingerprint == {"schema": "fixture_renderer_v1"}
        assert batch_size == 2
        return backend

    def execute(root, request_path, render):
        assert root == output
        assert render is backend
        consumed.append(request_path)
        return request_path.with_suffix(".dataset.json")

    monkeypatch.setattr(generate_court_scale, "LocalNHTRenderer", renderer)
    monkeypatch.setattr(generate_court_scale, "execute_request", execute)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_court_scale",
            "render",
            "--output-root",
            "output",
            "--request",
            "output/request-0.json",
            "output/request-1.json",
            "--batch-size",
            "2",
        ],
    )

    generate_court_scale.main()

    assert consumed == requests
    catalog = json.loads((output / "review-catalog.json").read_text())
    assert catalog["dataset_versions"] == [
        str(path.with_suffix(".dataset.json")) for path in requests
    ]
