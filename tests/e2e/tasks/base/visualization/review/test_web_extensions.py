from pathlib import Path

from fastapi.testclient import TestClient

from src.tasks.base.visualization.review.web import create_review_app
from tests.support.tasks.base.visualization.review.web_extensions_fixtures import (
    Service,
)


def test_default_shared_assets_and_routes_are_preserved() -> None:
    client = TestClient(create_review_app(Service(), title="Test", task="test"))
    assert "/static/app.js" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/api/catalog").json() == {"task": "test"}
    assert client.get("/static/undeclared.js").status_code == 404


def test_extensions_load_before_shared_module_and_do_not_replace_it(
    tmp_path: Path,
) -> None:
    script = tmp_path / "inspection.js"
    script.write_text("window.inspection = true;", encoding="utf-8")
    style = tmp_path / "inspection.css"
    style.write_text(".inspection { color: red; }", encoding="utf-8")
    client = TestClient(
        create_review_app(
            Service(),
            title="Test",
            task="test",
            extra_static={"inspection.js": script, "inspection.css": style},
            extra_modules=("inspection.js",),
            extra_stylesheets=("inspection.css",),
        )
    )
    html = client.get("/").text
    assert html.index("/static/inspection.js") < html.index("/static/app.js")
    assert "/static/style.css" in html and "/static/inspection.css" in html
    assert client.get("/static/inspection.js").text == script.read_text()
    assert client.get("/static/app.js").text != script.read_text()
    assert client.get("/api/scene/buffer?form=single&scene=scene").content == b"data"
