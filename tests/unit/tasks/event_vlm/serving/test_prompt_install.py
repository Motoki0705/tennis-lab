"""Exercise first install, alias migration, and repeat installs."""

import json
from typing import Any

import httpx
import pytest

from src.tasks.event_vlm.serving.ui_plugins.__main__ import (
    _install_prompts,
    prompt_form,
)


@pytest.mark.parametrize("state", ["fresh", "legacy", "duplicates", "inactive"])
def test_install_leaves_one_prompt_per_command(state: str) -> None:
    prompts: dict[str, dict[str, Any]] = {}
    if state != "fresh":
        prompts.update(
            {
                "manual": {"id": "manual", **prompt_form()},
                "picker": {
                    "id": "picker",
                    "command": "/event-vlm-picker",
                    "name": "Event VLM サンプル選択",
                    "content": "/samples",
                },
                "video": {
                    "id": "video",
                    "command": "/event-vlm-video",
                    "name": "Event VLM 動画の入力設定",
                    "content": "/video",
                },
                "unrelated": {
                    "id": "unrelated",
                    "command": "/notes",
                    "name": "Keep",
                    "content": "Notes",
                },
            }
        )
        for prompt in prompts.values():
            prompt["is_active"] = True
    if state == "duplicates":
        prompts["canonical"] = {
            **prompts["picker"],
            "id": "canonical",
            "command": "/samples",
            "name": "old title",
        }
    if state == "inactive":
        prompts["picker"]["is_active"] = False
    mutations = []

    def route(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api/v1/prompts/")
        if request.method == "GET":
            assert path == "list"
            return httpx.Response(
                200, json={"items": list(prompts.values()), "total": len(prompts)}
            )
        mutations.append(path)
        if request.method == "DELETE":
            del prompts[path.split("/")[1]]
            return httpx.Response(200, json=True)
        if path.endswith("/toggle"):
            toggled = prompts[path.split("/")[1]]
            toggled["is_active"] = not toggled["is_active"]
            return httpx.Response(200, json=toggled)
        data = json.loads(request.content)
        key = path.split("/")[1] if path.endswith("/update") else f"new-{len(prompts)}"
        assert not any(
            data["command"] == prompt["command"]
            for row_id, prompt in prompts.items()
            if row_id != key
        )
        prompts[key] = {
            "id": key,
            "is_active": prompts.get(key, {}).get("is_active", True),
            **data,
        }
        return httpx.Response(200, json=prompts[key])

    with httpx.Client(
        base_url="http://localhost", transport=httpx.MockTransport(route)
    ) as client:
        _install_prompts(client)
        first_install = len(mutations)
        _install_prompts(client)
    assert first_install == len(mutations)
    by_command = {prompt["command"]: prompt["id"] for prompt in prompts.values()}
    expected = {"/event-vlm", "/samples", "/video"}
    if state != "fresh":
        expected.add("/notes")
        assert by_command["/video"] == "video"
        assert by_command["/event-vlm"] == "manual"
        assert by_command["/samples"] == (
            "canonical" if state == "duplicates" else "picker"
        )
    assert set(by_command) == expected
    assert all(prompt["is_active"] for prompt in prompts.values())
    assert len(prompts) == len(expected)
