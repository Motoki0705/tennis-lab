"""Install Event VLM in a local Open WebUI instance or list A1 sample IDs."""

from __future__ import annotations

import argparse
import getpass
import json
import os
from html import escape
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

import httpx

from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathContractError,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.paths import PROJECT_ROOT

from ..gateway.config import GatewayConfig
from ..gateway.replay import M4_NODE, M5_NODE, evaluation_node
from ..provenance import model_provenance
from ..registry import Registry
from ..registry.schema import AdapterSource
from ..video_chat import VIDEO_COMMAND, VIDEO_MODELS
from .comparison import (
    A1_DATASET,
    DB_QA_UNAVAILABLE,
    EVALUATION,
    OPTIONS,
    PICKER_COMMAND,
    REPLAY_IDS,
)

WEBUI_VERSION = "0.14.0"
FILTER_ID = "tennis_lab_event_vlm"
PROMPT_COMMAND = "/event-vlm"
SAMPLE_EXAMPLE = "video_000/clip_023/oracle_gt/e025"
MODEL_NAMES = {
    "m2-base": "M2 未学習",
    "m2-a1-e03": "M2 A1 SFT epoch-03",
    "m2-mixed-e01": "M2 混合 SFT epoch-01",
    "m2-grpo-runA-e01": "M2 RL Run A epoch-01",
    "m4-replay": "M4 リプレイ",
    "m5-replay": "M5 リプレイ",
}
REPLAY_NODES = dict(zip(REPLAY_IDS, (M4_NODE, M5_NODE), strict=True))
PATH_BOUNDARY = NonHydraPathBoundary(
    name="event_vlm.serving.ui_plugins",
    fields=(
        BoundaryPathField(
            "gateway_config",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
        ),
    ),
)


def loopback_origin(value: str) -> str:
    url = urlsplit(value)
    if (
        url.scheme != "http"
        or url.hostname != "127.0.0.1"
        or url.username is not None
        or url.password is not None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
        or url.port == 0
    ):
        raise ValueError(f"127.0.0.1 の HTTP origin を指定してください。{value}")
    return f"http://127.0.0.1:{url.port}" if url.port else "http://127.0.0.1"


def _select(name: str, label: str, options: list[str], default: str) -> str:
    values = json.dumps(options, ensure_ascii=False, separators=(",", ":"))
    return (
        f'{{{{{name} | select:label="{label}":options={values}:'
        f'default="{default}":required}}}}'
    )


def prompt_form() -> dict[str, str]:
    dataset = _select(
        "dataset", "データセット", [A1_DATASET, DB_QA_UNAVAILABLE], A1_DATASET
    )
    split = _select("split", "split", ["train", "val"], "val")
    sample = f'{{{{sample_id | text:label="サンプルID":default="{SAMPLE_EXAMPLE}":required}}}}'
    settings = [
        f"{label}={_select(key, label, [EVALUATION, *values], EVALUATION)}"
        for label, (key, values) in OPTIONS.items()
    ]
    return {
        "command": PROMPT_COMMAND,
        "name": "Event VLM サンプル比較",
        "content": "\n".join([f"/sample {dataset} {split} {sample}", *settings]),
    }


def _code(value: Any) -> str:
    safe = escape(str(value)).replace("`", "&#96;")
    return f"`{safe}`"


def _fields(fields: dict[str, Any]) -> str:
    return " · ".join(
        f"{key} {_code(value)}" for key, value in fields.items() if value is not None
    )


def _node_link(knowledge: str, node_id: str, link: str) -> str:
    return f"[{node_id}]({knowledge}{link})"


def _provenance(
    config: GatewayConfig, registry: Registry, model_id: str, knowledge: str
) -> str:
    if model_id in REPLAY_NODES:
        node = evaluation_node(config.knowledge_root, REPLAY_NODES[model_id])
        info = node.config
        return "\n".join(
            [
                f"- ベース　{_code(info['model'])} · {_code(info['revision'])}",
                "- 手法　保存済み評価のリプレイ",
                f"- 評価データ　{_code(info['dataset'])} · {_code(info['split'])}",
                f"- knowledge　{_node_link(knowledge, node.node_id, node.link)}",
            ]
        )

    entry = registry.resolve_model(model_id)
    card = model_provenance(
        registry,
        model_id,
        knowledge_root=config.knowledge_root,
        checkpoint_root=config.checkpoint_root,
    )
    base = dict(card.base)
    checkpoint = {
        key: value
        for key, value in card.checkpoint.items()
        if key not in ("config", "files", "progress", "model_files_sha256")
    }
    if isinstance(entry.source, AdapterSource):
        base["base_model_id"] = entry.source.base_model_id
        checkpoint["epoch"] = PurePosixPath(entry.source.drive_path).name
    progress = card.checkpoint.get("progress")
    if progress is not None:
        checkpoint["step"] = f"step {progress['step']}"
    nodes = ([card.training] if card.training else []) + list(card.validation)
    links = " · ".join(_node_link(knowledge, node.node_id, node.link) for node in nodes)
    lines = [
        f"- ベース　{_fields(base)}",
        f"- 手法　{_code(card.method)}",
        f"- 学習データ　{_fields(card.data) or 'なし'}",
    ]
    if checkpoint:
        lines.append(f"- 学習checkpoint　{_fields(checkpoint)}")
    if isinstance(entry.source, AdapterSource) and (
        bf16 := card.checkpoint.get("model_files_sha256")
    ):
        lines.append(f"- 統合BF16の照合値　SHA-256 {_code(bf16)}")
    lines.append(f"- {links if links else card.knowledge_status}")
    return "\n".join(lines)


def _install_filter(client: httpx.Client) -> None:
    functions = "/api/v1/functions"
    form = {
        "id": FILTER_ID,
        "name": "Event VLM Comparison",
        "content": Path(__file__).with_name("open_webui_filter.py").read_text("utf-8"),
        "meta": {"description": "Event VLM のサンプル比較・添付動画との会話・入力映像"},
    }
    existing = next(
        (
            row
            for row in client.get(f"{functions}/").raise_for_status().json()
            if row["id"] == FILTER_ID
        ),
        None,
    )
    route = f"{functions}/id/{FILTER_ID}"
    if existing is None:
        existing = (
            client.post(f"{functions}/create", json=form).raise_for_status().json()
        )
    else:
        existing = client.get(route).raise_for_status().json()
        if existing["content"] != form["content"]:
            existing = (
                client.post(f"{route}/update", json=form).raise_for_status().json()
            )
    if existing["is_global"]:
        client.post(f"{route}/toggle/global").raise_for_status()
    if not existing["is_active"]:
        client.post(f"{route}/toggle").raise_for_status()


def _install_prompts(client: httpx.Client) -> None:
    prompts = "/api/v1/prompts"
    existing: dict[str, Any] = {}
    page = 1
    while True:
        result = (
            client.get(f"{prompts}/list", params={"page": page})
            .raise_for_status()
            .json()
        )
        existing.update((row["command"], row) for row in result["items"])
        if not result["items"] or len(existing) >= result["total"]:
            break
        page += 1
    picker = {
        "command": PICKER_COMMAND,
        "name": "Event VLM サンプル選択",
        "content": PICKER_COMMAND,
    }
    video = {
        "command": VIDEO_COMMAND,
        "name": "Event VLM 動画の入力設定",
        "content": VIDEO_COMMAND,
    }
    for form, alias in (
        (prompt_form(), None),
        (picker, "/event-vlm-picker"),
        (video, "/event-vlm-video"),
    ):
        current = existing.get(form["command"])
        legacy = existing.get(alias) if alias else None
        if alias and current is not None and current["content"] != form["content"]:
            raise ValueError(f"{form['command']} は別のプロンプトで使われています。")
        if legacy is not None and legacy["content"] != form["content"]:
            raise ValueError(
                f"既存の {alias} の内容が Event VLM の登録と一致しません。"
            )
        if current is None and legacy is not None:
            current, legacy = legacy, None
        if current is None:
            current = (
                client.post(f"{prompts}/create", json=form).raise_for_status().json()
            )
        elif any(current[key] != value for key, value in form.items()):
            current = (
                client.post(f"{prompts}/id/{current['id']}/update", json=form)
                .raise_for_status()
                .json()
            )
        if not current["is_active"]:
            client.post(f"{prompts}/id/{current['id']}/toggle").raise_for_status()
        if legacy is not None:
            deleted = client.delete(f"{prompts}/id/{legacy['id']}/delete")
            if deleted.raise_for_status().json() is not True:
                raise ValueError(f"重複した {alias} を削除できませんでした。")


def _model_form(
    model: dict[str, Any],
    gateway: str,
    provenance: str,
) -> dict[str, Any]:
    model_id = model["id"]
    return {
        "id": model_id,
        "name": MODEL_NAMES.get(model_id, model_id),
        "base_model_id": None,
        "params": {},
        "meta": {
            "description": model["description"],
            "filterIds": [FILTER_ID],
            "event_vlm_gateway": gateway,
            "event_vlm_provenance": provenance,
            "capabilities": {
                "builtin_tools": False,
                "file_upload": model_id in VIDEO_MODELS or model_id in REPLAY_IDS,
                "file_context": False,
                "vision": False,
                "web_search": False,
                "image_generation": False,
                "code_interpreter": False,
            },
        },
    }


def _install_models(client: httpx.Client, forms: list[dict[str, Any]]) -> None:
    models = "/api/v1/models"
    for form in forms:
        response = client.get(f"{models}/model", params={"id": form["id"]})
        if response.status_code == 404:
            client.post(f"{models}/create", json=form).raise_for_status()
            continue
        model = response.raise_for_status().json()
        if (
            not model["is_active"]
            or any(
                model[key] != form[key] for key in ("name", "base_model_id", "params")
            )
            or any(
                model["meta"].get(key) != value for key, value in form["meta"].items()
            )
        ):
            client.post(f"{models}/model/update", json=form).raise_for_status()


def _install(
    config: GatewayConfig, registry: Registry, args: argparse.Namespace
) -> None:
    webui = loopback_origin(args.webui_url)
    knowledge = loopback_origin(args.knowledge_url)
    gateway = f"http://127.0.0.1:{config.port}"
    with httpx.Client(trust_env=False, timeout=30) as source:
        advertised = (
            source.get(f"{gateway}/v1/models").raise_for_status().json()["data"]
        )
    forms = [
        _model_form(
            model, gateway, _provenance(config, registry, model["id"], knowledge)
        )
        for model in advertised
    ]
    with httpx.Client(base_url=webui, trust_env=False, timeout=30) as client:
        version = client.get("/api/version").raise_for_status().json()["version"]
        if version != WEBUI_VERSION:
            raise ValueError(
                f"Open WebUI {WEBUI_VERSION} が必要です。実際の版は {version} です。"
            )
        password = os.environ.get("WEBUI_ADMIN_PASSWORD") or getpass.getpass(
            "Open WebUI 管理者のパスワード: "
        )
        auth = (
            client.post(
                "/api/v1/auths/signin", json={"email": args.email, "password": password}
            )
            .raise_for_status()
            .json()
        )
        if auth["role"] != "admin":
            raise ValueError("Open WebUI の管理者アカウントが必要です。")
        client.headers["Authorization"] = f"Bearer {auth['token']}"
        connection = client.get("/openai/config").raise_for_status().json()
        if connection["OPENAI_API_BASE_URLS"] != [f"{gateway}/v1"]:
            raise ValueError(
                "Open WebUI の OpenAI 接続先を gateway のみに設定してください。"
            )
        _install_filter(client)
        _install_prompts(client)
        _install_models(client, forms)

    selected = ",".join(form["id"] for form in forms)
    print(f"{webui}/?models={selected}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway-config", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    install = sub.add_parser("install")
    install.add_argument("--webui-url", default="http://127.0.0.1:45881")
    install.add_argument("--knowledge-url", default="http://127.0.0.1:3000")
    install.add_argument("--email", required=True)
    samples = sub.add_parser("samples")
    samples.add_argument("--split", choices=("train", "val"), required=True)
    args = parser.parse_args()

    try:
        roots = RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=PROJECT_ROOT,
            checkpoint_root=PROJECT_ROOT,
            artifact_root=PROJECT_ROOT,
            output_root=PROJECT_ROOT,
            cache_root=PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
        paths = PATH_BOUNDARY.validate(
            {"gateway_config": args.gateway_config.expanduser().absolute()},
            resolver=PathResolver(roots),
            independent_artifact_inputs=True,
        )
        config = GatewayConfig.load(paths.declared("gateway_config").path)
        registry = Registry.load(config.registry)
        if args.command == "install":
            _install(config, registry, args)
        else:
            for sample in registry.list_samples(
                A1_DATASET, args.split, data_root=config.data_root
            ):
                print(sample.sample_id)
    except (OSError, ValueError, PathContractError, httpx.HTTPError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
