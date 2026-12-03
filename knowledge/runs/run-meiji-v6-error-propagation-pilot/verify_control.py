"""Regenerate both unedited Auto ingests through the observation replay adapters."""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

from src.tennis_scene.analytics.comparison.inputs import FrozenRelease
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.geometry import BallTrajectory
from src.tennis_scene.analytics.ingest.auto import (
    AutoClip,
    read_auto_identities,
    read_auto_release,
    read_settings,
)
from src.tennis_scene.analytics.ingest.auto_store import persist_auto_ingest
from src.tennis_scene.analytics.ingest.projection import project_auto_clip
from src.tennis_scene.evaluation.ball3d.retriangulation import (
    ball_fit_hashes,
    read_ball_fit_input,
)


def main() -> None:
    root = Path(os.environ["RELEASE_ROOT"])
    pin = os.environ["MANIFEST_SHA256"]
    out = Path(os.environ["OUT"])
    owner = int(os.environ["OWNER"])
    release = FrozenRelease.read(root, pin)
    sidecars = read_auto_identities(Path(os.environ["LINKS_DIR"]), os.environ["LINKS_SHA256"], pin)
    settings = read_settings(Path(os.environ["MATCH_SETTINGS"]))
    if settings.sha256 != os.environ["MATCH_SETTINGS_SHA256"]:
        raise ValueError("Match settings differ from the C14 reference")
    fit_hashes = {}
    stream_count = 0

    def project(clip: AutoClip) -> AutoClip:
        nonlocal stream_count
        row = release.rows[clip.clip.clip_id]
        native = read_ball_fit_input(root, row)
        refit = native.fit(native.uv_px, native.usable)
        hashes = ball_fit_hashes(refit, native.image_size)
        if hashes != row["ball"]["npy_sha256"]:
            fields = [name for name, digest in hashes.items() if row["ball"]["npy_sha256"].get(name) != digest]
            raise ValueError(f"{clip.clip.clip_id} no-intervention fit differs from the release: {fields}")
        fit_hashes[clip.clip.clip_id] = hashes
        projected = project_auto_clip(
            clip,
            trajectory=BallTrajectory(refit.trajectory.positions, refit.trajectory.valid, clip.observed.fps),
        )
        if projected.stream != clip.stream or projected.provenance != clip.provenance:
            raise ValueError(f"{clip.clip.clip_id} no-intervention rule stream or provenance differs")
        stream_count += 1
        return projected

    started = perf_counter()
    source = read_auto_release(root, pin, settings, sidecars, project=project)
    (out / "adapter-control.json").write_text(
        json.dumps(
            {"ball_npy_sha256": fit_hashes, "identical_rule_streams": stream_count},
            indent=2, sort_keys=True,
        ) + "\n"
    )
    print(f"Verified {5 * len(fit_hashes)} ball arrays and {stream_count} rule streams in {perf_counter() - started:.2f} s", flush=True)
    engine = analytics_engine()
    try:
        for name, oracle in (("auto", True), ("auto-observed", False)):
            started = perf_counter()
            result = persist_auto_ingest(
                engine, owner, source, settings, sidecars, oracle_clip_boundaries=oracle,
            )
            (out / f"{name}-ingest.json").write_text(json.dumps(result, indent=2) + "\n")
            (out / f"{name}-ingest.seconds").write_text(f"{perf_counter() - started:.2f}\n")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
