"""Keep the sampling presets and the values reaching vLLM in sync."""

import pytest
from pydantic import ValidationError

from src.tasks.event_vlm.serving.gateway.conditions import ChatRequest, resolve


@pytest.mark.parametrize(
    ("options", "thinking", "applied", "vllm_seed"),
    [
        (
            {"generation_preset": "qwen-thinking"},
            True,
            (1.0, 0.95, 20, 1.5),
            2111761535338290076,
        ),
        (
            {"generation_preset": "qwen-instruct"},
            False,
            (0.7, 0.8, 20, 1.5),
            2111761535338290076,
        ),
        (
            {"generation_preset": "rl-run-a"},
            True,
            (0.7, 0.8, 20, 0),
            2111761535338290076,
        ),
        (
            {
                "generation_preset": "custom",
                "temperature": 0.4,
                "top_p": 0.65,
                "top_k": 13,
                "presence_penalty": -0.5,
                "seed": "9223372036854775807",
            },
            False,
            (0.4, 0.65, 13, -0.5),
            2405613805956154196,
        ),
    ],
)
def test_presets_are_named_and_forward_the_selected_values(
    options: dict[str, object],
    thinking: bool,
    applied: tuple[float, ...],
    vllm_seed: int,
) -> None:
    request = ChatRequest.model_validate(
        {
            "model": "m2-base",
            "messages": [{"role": "user", "content": "/sample val row-1"}],
            "tennis_lab": options,
        }
    )
    _, condition, preset = resolve(
        request.model, qa=False, is_contact=True, overrides=request.overrides()
    )
    assert preset == options["generation_preset"]
    assert condition.enable_thinking is thinking
    body = condition.request_body(request.model, "row-1", [])
    assert (
        tuple(
            body[key] for key in ("temperature", "top_p", "top_k", "presence_penalty")
        )
        == applied
    )
    assert body["seed"] == vllm_seed


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("temperature", -0.1),
        ("temperature", 0.001),
        ("temperature", 2.1),
        ("top_p", 0),
        ("top_p", 1.001),
        ("top_k", -1),
        ("top_k", 1.5),
        ("top_k", 248321),
        ("presence_penalty", 2.01),
        ("presence_penalty", -2.01),
        ("seed", "9223372036854775808"),
        ("seed", -1),
        ("seed", "1e3"),
    ],
)
def test_out_of_range_sampling_is_rejected_at_the_request_boundary(
    key: str, value: float | int | str
) -> None:
    with pytest.raises(ValidationError, match=key):
        ChatRequest.model_validate(
            {
                "model": "m2-base",
                "messages": [{"role": "user", "content": "/sample val row-1"}],
                "tennis_lab": {key: value},
            }
        )


@pytest.mark.parametrize("invalid", [{"seed": 2}, {"top_p": 0.9}, {"top_k": 3}])
def test_greedy_rejects_overrides_vllm_would_ignore(invalid: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="nonzero temperature|temperature が 0"):
        resolve("m2-base", qa=False, is_contact=True, overrides=invalid)
