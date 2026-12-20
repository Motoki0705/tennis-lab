from typing import Any


class Service:
    def catalog(self) -> dict[str, Any]:
        return {"task": "test"}

    def scenes(self, form: str) -> dict[str, Any]:
        return {"form": form, "scenes": []}

    def scene(
        self, form: str, scene_id: str, revision: str | None = None
    ) -> dict[str, Any]:
        return {"scene_id": scene_id}

    def buffer(self, form: str, scene_id: str, revision: str | None = None) -> bytes:
        return b"data"
