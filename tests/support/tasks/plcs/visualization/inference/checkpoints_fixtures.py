from __future__ import annotations


def _config(
    *,
    model_name: str,
    selector: str,
    input_profile: str | None,
    scene_dir: str,
    max_views: int | None = None,
    max_seq_len: int | None = None,
) -> dict[str, object]:
    model: dict[str, object] = {"name": model_name}
    if input_profile is not None:
        model["io"] = {"input_profile": input_profile}
    if max_views is not None:
        model["max_views"] = max_views
    if max_seq_len is not None:
        model["max_seq_len"] = max_seq_len
    return {
        "model": model,
        "court_keypoints": {"selector": selector},
        "data": {"scene_dir": scene_dir},
    }
