"""Closed, operator-owned control UI assets for ``--ui explain_html.web:files``."""

from runtime.context import ops_root


def files() -> dict[str, bytes]:
    root = ops_root() / "explain_html/web"
    return {
        name: (root / name).read_bytes()
        for name in ("index.html", "app.js", "app.css", "icon.svg")
    }
