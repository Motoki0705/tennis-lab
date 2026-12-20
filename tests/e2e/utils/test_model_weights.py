from __future__ import annotations

import hashlib
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx2 as httpx
import pytest
from huggingface_hub import constants as hub_constants
from huggingface_hub import file_download as hub_file_download
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.utils import _detect_agent as hub_detect_agent
from huggingface_hub.utils import _http as hub_http

from src.utils import model_weights as weights
from tests.support.model_weights import published as published
from tests.support.model_weights import published_content as published_content


@pytest.mark.parametrize("revision", ["main", "a" * 40], ids=["branch", "commit"])
@pytest.mark.parametrize("method", ["HEAD", "GET"])
@pytest.mark.parametrize("failure", ["timeout", "503"])
def test_cli_rejects_http_failure_with_valid_hub_cache(
    tmp_path: Path,
    published_content: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    revision: str,
    method: str,
    failure: str,
) -> None:
    cache = tmp_path / "hub-cache"
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(hub_constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", True)
    monkeypatch.setattr(hub_constants, "HF_TOKEN_PATH", str(tmp_path / "no-token"))
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(
        hub_detect_agent, "_registry", {"standardEnvVars": [], "harnesses": {}}
    )
    # The downloader retries transport timeouts; exercise retries without real delays.
    monkeypatch.setattr(
        hub_file_download, "time", SimpleNamespace(sleep=lambda _: None)
    )
    weight = weights.PUBLISHED_WEIGHTS[1]
    content = published_content[weight.name]
    requests: list[str] = []
    fail_requests = False

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request.method)
        if fail_requests and request.method == method:
            if failure == "timeout":
                raise httpx.ReadTimeout("simulated Hub timeout", request=request)
            return httpx.Response(503)
        if request.method == "HEAD":
            return httpx.Response(
                200,
                headers={
                    "X-Repo-Commit": "a" * 40,
                    "ETag": f'"{weight.sha256}"',
                    "Content-Length": str(len(content)),
                },
            )
        assert request.method == "GET"
        return httpx.Response(200, content=content)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(hub_http, "get_session", lambda: client)
        # Populate a real Hub blob, snapshot and branch ref through the actual
        # downloader. Only its HTTP transport is replaced, including on failure.
        cached = Path(
            weights.hf_hub_download(
                repo_id=weights.MODEL_REPO,
                filename=weight.filename,
                revision=revision,
            )
        )
        assert cached.is_relative_to(cache)
        assert hashlib.sha256(cached.read_bytes()).hexdigest() == weight.sha256
        assert requests == ["HEAD", "GET"]
        requests.clear()
        fail_requests = True
        root = tmp_path / "ckpt"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "model_weights",
                "--checkpoint-root",
                str(root),
                "--model",
                weight.name,
                "--revision",
                revision,
            ],
        )
        transport_error = httpx.ReadTimeout if failure == "timeout" else HfHubHTTPError
        expected_error = ValueError if method == "HEAD" else transport_error
        with pytest.raises(expected_error) as error:
            runpy.run_module("src.utils.model_weights", run_name="__main__")
        # HEAD errors are chained by huggingface_hub; GET errors propagate directly.
        underlying = error.value.__cause__ if method == "HEAD" else error.value
        assert isinstance(underlying, transport_error)
        if isinstance(underlying, HfHubHTTPError):
            assert underlying.response.status_code == 503
        if method == "HEAD":
            assert requests and set(requests) == {"HEAD"}
        else:
            assert requests[0] == "HEAD" and set(requests[1:]) == {"GET"}
        assert not root.exists()
        assert cached.read_bytes() == content
        assert "Verified" not in capsys.readouterr().out


def test_cli_selects_one_model_and_verifies_offline(
    tmp_path: Path,
    published: tuple[dict[str, bytes], Mock],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "ckpt"
    weights.ensure_weights(root, model="ball")
    published[1].reset_mock()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "model_weights",
            "--checkpoint-root",
            str(root),
            "--model",
            "ball",
            "--verify-only",
        ],
    )
    runpy.run_module("src.utils.model_weights", run_name="__main__")
    assert (
        capsys.readouterr().out.strip()
        == f"Verified {root / weights.PUBLISHED_WEIGHTS[1].filename}"
    )
    published[1].assert_not_called()
