"""Data integrity, input-coordinate mapping, retries and resumability."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests
from PIL import Image

from src.synthetic_data_generation.appearance.contracts import (
    VariantConfig,
)
from src.synthetic_data_generation.appearance.generation import (
    next_request,
    record_result,
)
from src.synthetic_data_generation.appearance.openai_api import (
    check_api_setup,
    generate_next,
)
from src.synthetic_data_generation.appearance.sampling import sample_indices
from src.synthetic_data_generation.appearance.validation import validate_ready
from src.synthetic_data_generation.appearance.workspace import (
    load_manifest,
    revise_generation_size,
    sha256,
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


def test_b00_sampling_preserves_original_split() -> None:
    indices = sample_indices(0, 248, 50)
    assert len(indices) == len(set(indices)) == 50
    assert indices[0] == 0 and indices[-1] == 248
    assert [index for index in indices if index % 8 == 0] == [
        0,
        40,
        56,
        96,
        152,
        192,
        208,
        248,
    ]


def test_expansion_keeps_paid_views_and_covers_interval() -> None:
    from src.synthetic_data_generation.appearance.sampling import extend_indices

    original = sample_indices(0, 248, 50)
    expanded = extend_indices(original, 100)
    assert len(expanded) == len(set(expanded)) == 100
    assert set(original).issubset(expanded)
    assert max(b - a for a, b in zip(expanded[:-1], expanded[1:], strict=True)) <= 3
    assert extend_indices(original, 50) == original
    assert extend_indices(original, 100) == expanded
    with pytest.raises(ValueError):
        extend_indices(original, 49)


def test_cli_config_resolves_checkout_and_explicit_external_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from omegaconf import OmegaConf

    from src.utils import hydra as hydra_support

    checkout = tmp_path / "different-checkout"
    monkeypatch.setattr(hydra_support, "PROJECT_ROOT", checkout)
    monkeypatch.delenv("APPEARANCE_DATA_ROOT", raising=False)
    monkeypatch.delenv("NHT_TRAINING_PYTHON", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY_FILE", raising=False)
    path = (
        Path(__file__).resolve().parents[4]
        / "src/synthetic_data_generation/configs/run_appearance_variant.yaml"
    )
    config = OmegaConf.load(path)
    variant = VariantConfig.model_validate(
        OmegaConf.to_container(config.variant, resolve=True)
    )
    assert variant.nht_source_root == checkout / "third_party/nht"
    assert (
        variant.source_workspace
        == checkout / "data/synthetic_data_generation/scenes/B00/reconstruction"
    )
    external = tmp_path / "shared-data"
    monkeypatch.setenv("APPEARANCE_DATA_ROOT", str(external))
    monkeypatch.setenv("NHT_TRAINING_PYTHON", str(tmp_path / "trainer/bin/python"))
    monkeypatch.setenv("OPENAI_API_KEY_FILE", str(tmp_path / "private.env"))
    variant = VariantConfig.model_validate(
        OmegaConf.to_container(config.variant, resolve=True)
    )
    assert variant.source_workspace == external / "scenes/B00/reconstruction"
    assert variant.training_python == tmp_path / "trainer/bin/python"
    assert (
        variant.api is not None and variant.api.api_key_file == tmp_path / "private.env"
    )


def test_common_metrics_uses_names_and_excludes_extra_validation_views() -> None:
    from src.synthetic_data_generation.appearance.reporting import common_metrics

    def metrics(value: float) -> dict[str, float]:
        return {"psnr": value, "ssim": value / 100, "lpips": 1 - value / 100}

    first = {"a.jpg": metrics(20), "c.jpg": metrics(30)}
    second = {"extra.jpg": metrics(99), "c.jpg": metrics(40), "a.jpg": metrics(22)}
    result = common_metrics([first, second])
    assert result["image_names"] == ["a.jpg", "c.jpg"]
    assert result["means"][0]["psnr"] == 25
    assert result["means"][1]["psnr"] == 31
    with pytest.raises(ValueError, match="no common"):
        common_metrics([first, {"other.jpg": metrics(3)}])


def test_explicit_input_resize_and_inverse_mapping(
    variant: Path, tmp_path: Path
) -> None:
    accept_next(variant, tmp_path)
    revise_generation_size(
        variant, (31, 18), reason="User requested native generator dimensions"
    )
    request = next_request(variant)
    assert request is not None
    with Image.open(request.referenced_image_paths[1]) as image:
        assert image.size == (31, 18)
    output = tmp_path / "generated.png"
    Image.new("RGB", (31, 18), (120, 45, 20)).save(output)
    result = record_result(
        variant,
        request.request_id,
        output,
        accepted=True,
        review_notes="Fixture matches explicit generation coordinate system",
    )
    assert result.accepted and result.raw_size == (31, 18)
    assert result.normalized_size == (32, 18)
    assert result.raw_sha256 == sha256(output)
    assert (
        result.processing is not None and "inverse recorded input" in result.processing
    )
    assert (variant / "provenance/revisions/0001/manifest.json").is_file()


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


def test_all_selected_frames_required_for_training(
    variant: Path, tmp_path: Path
) -> None:
    accept_next(variant, tmp_path)
    with pytest.raises(ValueError, match="Unaccepted"):
        validate_ready(variant, load_manifest(variant))
    for _ in range(4):
        accept_next(variant, tmp_path)
    assert next_request(variant) is None
    validate_ready(variant, load_manifest(variant))
    (variant / "generation/accepted/extra.jpg").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="exactly match"):
        validate_ready(variant, load_manifest(variant))


def test_reference_mutation_is_detected(variant: Path, tmp_path: Path) -> None:
    accept_next(variant, tmp_path)
    Image.new("RGB", (32, 18)).save(variant / "reference/clay.png")
    with pytest.raises(ValueError, match="Accepted image changed"):
        next_request(variant)


def test_api_key_missing_fails_before_claim_or_network(
    api_variant: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_manifest(api_variant).config
    assert config.api is not None
    config.api.api_key_file.write_text("OPENAI_API_KEY=\n")
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: pytest.fail(
            "Missing key must not send network requests"
        ),
    )
    assert check_api_setup(api_variant)["key_configured"] is False
    with pytest.raises(ValueError, match="currently missing"):
        generate_next(api_variant)
    assert load_manifest(api_variant).pending is None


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


@pytest.mark.parametrize("padding", [490, 499, 500])
def test_api_error_redacts_key_before_truncating(
    api_variant: Path, monkeypatch: pytest.MonkeyPatch, padding: int
) -> None:
    response = requests.Response()
    response.status_code = 401
    response._content = json.dumps(
        {"error": {"message": "x" * padding + "sk-test-never-log" + " denied"}}
    ).encode()
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: response)
    with pytest.raises(RuntimeError, match="request failed"):
        generate_next(api_variant)
    for path in api_variant.rglob("*.json"):
        assert "sk-test" not in path.read_text()


def test_api_wrong_dimensions_cannot_be_accepted(
    api_variant: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        requests, "post", lambda *args, **kwargs: api_response((1535, 864))
    )
    result = generate_next(api_variant)
    accepted = record_result(
        api_variant,
        result["request_id"],
        Path(result["path"]),
        accepted=True,
        review_notes="Dimension gate must overrule acceptance",
    )
    assert not accepted.accepted
    assert load_manifest(api_variant).reference_accepted_attempt is None


def test_api_output_tampering_cannot_trigger_regeneration(
    api_variant: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: api_response())
    result = generate_next(api_variant)
    Path(result["path"]).write_bytes(b"changed")
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: pytest.fail("Tampered cache must fail closed"),
    )
    with pytest.raises(ValueError, match="Saved API result"):
        generate_next(api_variant)
