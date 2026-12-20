from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path

import pytest
import requests
import yaml
from PIL import Image

from src.synthetic_data_generation.appearance.contracts import (
    OpenAIImageConfig,
    VariantConfig,
)
from src.synthetic_data_generation.appearance.generation import (
    next_request,
    record_result,
)
from src.synthetic_data_generation.appearance.workspace import (
    load_manifest,
    prepare,
)


@pytest.fixture
def variant(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    (source / "frames/images").mkdir(parents=True)
    (source / "sfm/model").mkdir(parents=True)
    for name in ("cameras", "images", "points3D", "rigs", "frames"):
        (source / "sfm/model" / f"{name}.bin").write_bytes(name.encode())
    (source / "run.json").write_text("{}")
    (source / "sfm/reconstruction.json").write_text("{}")
    (source / "resolved-config.yaml").write_text(
        yaml.safe_dump({"nht_training": {"test_every": 8}})
    )
    records = []
    for index in range(10):
        name = f"frame_{index:06d}.jpg"
        Image.new("RGB", (32, 18), (index, 90, 70)).save(
            source / "frames/images" / name
        )
        records.append({"filename": name, "accepted": True})
    (source / "frames/frames.json").write_text(json.dumps({"frames": records}))
    config = VariantConfig(
        source_workspace=source,
        output_root=tmp_path / "variant",
        last_index=9,
        sample_count=4,
        reference_index=4,
        nht_source_root=tmp_path / "nht",
        training_python=tmp_path / "python",
    )
    prepare(config)
    return Path(config.output_root)


def accept_next(root: Path, tmp_path: Path, size: tuple[int, int] = (32, 18)) -> str:
    request = next_request(root)
    assert request is not None
    path = tmp_path / f"{request.request_id}.png"
    Image.new("RGB", size, (170, 65, 25)).save(path)
    record_result(
        root,
        request.request_id,
        path,
        accepted=True,
        review_notes="Synthetic fixture: known dimensions and uniform pixels",
    )
    return str(request.target)


@pytest.fixture
def api_variant(variant: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    secret = tmp_path / "openai.env"
    secret.write_text("OPENAI_API_KEY=sk-test-never-log\n")
    config: VariantConfig = load_manifest(variant).config.model_copy(
        update={
            "output_root": variant.with_name("api-variant"),
            "generation_provider": "openai_api",
            "generation_size": (1536, 864),
            "api": OpenAIImageConfig(api_key_file=secret),
        }
    )
    prepare(config)
    return Path(config.output_root)


def api_response(size: tuple[int, int] = (1536, 864)) -> requests.Response:
    encoded = BytesIO()
    Image.new("RGB", size, (140, 60, 20)).save(encoded, format="PNG")
    response = requests.Response()
    response.status_code = 200
    response.headers["x-request-id"] = "req-fixture"
    response._content = json.dumps(
        {
            "created": 123,
            "data": [{"b64_json": base64.b64encode(encoded.getvalue()).decode()}],
            "usage": {"total_tokens": 10},
        }
    ).encode()
    return response
