"""Publish the finished S1 edits with the primary worker's frozen-input verifier."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from make_request import write_json
from production_appearance import (
    PLAN_SCHEMA,
    REPO,
    checked_path,
    completed,
    render_views,
    require_qa_pass,
)
from run_gsir import check_file, read_json, sha256

PUBLISHER_SHA = "cbcaab2aa8bd884e8d9c835d29ea38a8ffbba8569802e5c941dc387446c8d54e"
FOUNDATION_SHA = "3cdf7b274b9fbbe68f391c8e41ea994504d617b419b0beb5dc51dbc374881b8d"


def rendered_jpegs(
    root: Path, plan: dict[str, Any], jobs: dict[str, str], qa_request: dict[str, Any],
) -> dict[str, dict[str, str]]:
    jpegs = {}
    for label in plan["stages"]:
        if not label.startswith("render-"):
            continue
        receipt, request = completed(root, label, plan)
        if receipt["run_id"] != jobs[label].removesuffix(".job"):
            raise ValueError(f"{label}: render receipt does not belong to the enqueued job")
        if any(request[name] != qa_request[name] for name in ("bake", "material")):
            raise ValueError(f"{label}: bake or material hash differs from the passing QA")
        _, assigned = render_views(label, plan)
        directory = root / label / "jpeg"
        expected = {f"{row['base_sample_id']}--{row['light_id']}.jpg" for row in assigned}
        if {path.name for path in directory.iterdir()} != expected:
            raise ValueError(f"{label}: JPEG inventory differs from the frozen edit IDs")
        for row in assigned:
            key = row["base_sample_id"]
            name = f"{key}--{row['light_id']}.jpg"
            ref = {"path": str(directory / name), "sha256": receipt["jpeg_publication"][name]}
            checked_path(ref)
            if key in jpegs:
                raise ValueError(f"{key}: the edit appears in more than one render shard")
            jpegs[key] = ref
    if list(jpegs) != [row["base_sample_id"] for row in plan["assignments"]["train"]] or len(jpegs) != 1024:
        raise ValueError("Publication needs the entire ordered inventory of 1,024 renders")
    return jpegs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    check_file(args.plan, args.plan_sha256)
    plan = read_json(args.plan, PLAN_SCHEMA)
    root = args.plan.parent
    manifest_path = checked_path(plan["manifest"])
    inputs = manifest_path.parent
    views = read_json(manifest_path, "court_weather_sun_view_manifest_v1")
    foundation_path = inputs / "foundation.json"
    check_file(foundation_path, FOUNDATION_SHA)
    foundation = json.loads(foundation_path.read_bytes())
    if foundation["view_manifest_sha256"] != plan["manifest"]["sha256"]:
        raise ValueError("The primary downstream request uses a different view freeze")
    expected_sha = foundation["view_manifest_sha256"]
    ready_script = checked_path(plan["readiness"])
    publisher = ready_script.with_name("publish.py")
    check_file(publisher, PUBLISHER_SHA)
    if Path(views["selection_files"]["train"]["path"]).parent != Path("pool"):
        raise ValueError("The primary publisher must use the frozen pool/appearance destination")
    if args.preflight:
        print("Verified the primary publisher, readiness checker and frozen appearance inputs")
        return

    require_qa_pass(root, plan, args.plan_sha256)
    ledger = json.loads((root / "enqueued.json").read_bytes())
    jobs = {row["stage"]: row["job_id"] for row in ledger["jobs"]}
    if ledger["plan_sha256"] != args.plan_sha256 or list(jobs) != list(plan["stages"]):
        raise ValueError("The appearance queue ledger does not cover this production plan")
    qa_render, qa_request = completed(root, "qa", plan)
    if qa_render["run_id"] != jobs["qa"].removesuffix(".job"):
        raise ValueError("The QA receipt does not belong to the enqueued job")
    jpegs = rendered_jpegs(root, plan, jobs, qa_request)
    report = root / "qa" / "no-edit-qa.json"
    runtime = read_json(checked_path(plan["runtime"]), "tennis_s1_runtime_v1")
    provenance = {
        "generator_commit": plan["render_fork"],
        "dependencies": {
            "fit_gsir_commit": plan["fit_fork"], "runtime_sha256": plan["runtime"]["sha256"],
            "nvdiffrast": runtime["nvdiffrast"], "native_wheels": runtime["build"]["wheels"],
            "rasterizer_overlay_sha256": plan["rasterizer_overlay_sha256"],
        },
        "weights": {
            "geometry_checkpoint_sha256": plan["geometry"]["sha256"],
            "geometry_sha256": plan["geometry_sha256"],
            "material_checkpoint_sha256": qa_request["material"]["sha256"],
            "baked_volume_sha256": qa_request["bake"]["sha256"],
        },
        "settings": {
            "plan_sha256": args.plan_sha256, "scene_sha256": plan["config"]["scene_sha256"],
            "lighting_sha256": plan["config"]["lighting_sha256"],
            "view_manifest_sha256": expected_sha, "bias_evidence_sha256": plan["bias_evidence"]["sha256"],
            "depth_bias_texels": plan["shadow"]["depth_bias_texels"], "qa_sha256": sha256(report),
            "job_ids": jobs,
        },
        "failed_sample_ids": [],
    }
    out = inputs / "pool/appearance/S1"
    if not out.exists():
        with TemporaryDirectory(dir=root, prefix="publish-s1-") as temporary:
            prep = Path(temporary)
            edited = prep / "edited"
            edited.mkdir()
            for key, ref in jpegs.items():
                (edited / f"{key}.jpg").hardlink_to(Path(ref["path"]))
            provenance_path = prep / "provenance.json"
            write_json(provenance_path, provenance)
            subprocess.run(
                [sys.executable, "-B", publisher, "--inputs", inputs, "--view-manifest-sha256", expected_sha,
                 "--condition", "S1", "--edited-jpegs", edited, "--provenance", provenance_path,
                 "--no-edit-qa", report],
                cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}, check=True,
            )

    variant_sha = sha256(out / "variant.json")
    qa_sha = sha256(report)
    published = json.loads((out / "publication.json").read_bytes())
    variant = json.loads((out / "variant.json").read_bytes())
    expected = {key: row["sha256"] for key, row in jpegs.items()}
    actual = {row["sample_id"].split(":", 1)[1]: row["sha256"] for row in variant["replacements"]}
    if published["provenance"] != provenance or actual != expected:
        raise ValueError("Existing S1 publication does not match the completed production renders")
    check_ready = runpy.run_path(str(ready_script))["check_ready"]
    check_ready(inputs, "S1", views["samples"], foundation, variant_sha, qa_sha)
    print(json.dumps({
        "condition": "S1", "variant": str(out / "variant.json"), "variant_sha256": variant_sha,
        "qa_sha256": qa_sha, "edits": len(jpegs), "publication_sha256": sha256(out / "publication.json"),
    }))


if __name__ == "__main__":
    main()
