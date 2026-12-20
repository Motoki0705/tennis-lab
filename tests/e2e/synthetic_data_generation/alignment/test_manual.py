from __future__ import annotations

from fastapi.testclient import TestClient

from src.synthetic_data_generation.alignment.manual.models import (
    EditRequest,
)
from src.synthetic_data_generation.alignment.manual.service import AlignmentEditor
from src.synthetic_data_generation.alignment.manual.web import create_app
from tests.support.manual_alignment import apply_request, edit_layout
from tests.support.manual_alignment import editor as editor
from tests.unit.synthetic_data_generation.alignment.conftest import (
    alignment_evidence as alignment_evidence,
)
from tests.unit.synthetic_data_generation.alignment.conftest import (
    alignment_policy as alignment_policy,
)


def test_api_requires_session_token_and_supports_preview_draft_apply(
    editor: AlignmentEditor,
) -> None:
    with TestClient(create_app(editor)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/editor.js").status_code == 200
        assert client.get("/static/resize.mjs").status_code == 200
        assert client.get("/api/heatmap").headers["content-type"] == "image/png"
        assert (
            client.post(
                "/api/apply", json=apply_request(editor).model_dump()
            ).status_code
            == 403
        )
        headers = {"x-editor-token": client.get("/api/state").json()["token"]}
        preview = client.post(
            "/api/preview",
            json={"layout": edit_layout().model_dump(), "camera_index": 0},
            headers=headers,
        )
        assert preview.status_code == 200, preview.text
        assert len(preview.json()["courts"]) == 3
        assert client.get("/api/cameras/0/image").status_code == 200
        assert client.get("/api/cameras/-1/image").status_code == 404
        assert (
            client.get("/api/state", headers={"Host": "evil.invalid"}).status_code
            == 400
        )
        draft = client.post(
            "/api/draft",
            json=EditRequest(
                revision=editor.revision, layout=edit_layout()
            ).model_dump(),
            headers=headers,
        )
        assert draft.status_code == 200, draft.text
        applied = client.post(
            "/api/apply", json=apply_request(editor).model_dump(), headers=headers
        )
        assert applied.status_code == 200, applied.text
