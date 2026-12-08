"""Check portable match metadata, component writer keys and retained input references."""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import re
from collections import Counter
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from src.tennis_scene.ball_positions import BallPositionObservations
from src.tennis_scene.match_manifest import read_match_inventory
from src.tennis_scene.multiview_pose.schema import FramePoseCandidates
from src.tennis_scene.multiview_scene.inputs import FrozenInputs, read_inputs
from src.tennis_scene.multiview_tracking.schema import PoseTracks
from src.tennis_scene.pipeline.components.ball.ball_reconstruction import BallReconstructionResult
from src.tennis_scene.pipeline.components.body.body_placement import BodyPlacementOutput
from src.tennis_scene.pipeline.components.body.body_view_selection import BodyViewSelectionOutput
from src.tennis_scene.pipeline.components.body.gvhmr import GVHMROutput
from src.tennis_scene.pipeline.components.body.hmr2_features import HMR2FeaturesOutput
from src.tennis_scene.pipeline.components.court.camera_alignment import CameraAlignmentOutput
from src.tennis_scene.pipeline.components.court.court_calibration import CourtCalibrationOutput
from src.tennis_scene.pipeline.components.court.court_kp import CourtKPResult
from src.tennis_scene.pipeline.components.court.court_side import CourtSideOutput
from src.tennis_scene.pipeline.components.events.event_detection import EventDetectionResult
from src.tennis_scene.pipeline.components.people.identity import PlayerIdentitiesOutput
from src.tennis_scene.pipeline.components.people.person_detection import PersonDetectionOutput
from src.tennis_scene.pipeline.components.people.person_features import PersonAppearanceFeaturesOutput, PersonPoseFeaturesOutput
from src.tennis_scene.pipeline.components.people.person_tracking import PersonTrackingOutput
from src.tennis_scene.pipeline.components.people.player_selection import PlayerSelectionOutput
from src.tennis_scene.pipeline.components.people.triangulation import PlayerTriangulationOutput
from src.tennis_scene.pipeline.observation_types import ObjectObservations
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.clip_store import prepare_artifact
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.tennis_scene.schema import SceneResult

LEGACY_TEXT = re.compile(
    r"meiji|multiview[-_]v\d+|video_000|(?<![a-z0-9_.])v[1-6](?![a-z0-9_])"
    r"|^\s*(?:/|[a-z]:[\\/])|(?:[\s\"'(=])/(?:home|mnt|media|tmp|opt)/", re.I,
)
ANNOTATION_ROUND = re.compile(r"元v1(?:注釈|の)|\[v2再注釈\]|V4注釈")
REF_FIELDS = {"artifact_id", "execution_key", "path", "schema", "sha256", "version"}
OUTPUT_TYPES = {
    "ball_triangulation": BallReconstructionResult,
    "body_placement": BodyPlacementOutput,
    "body_view_selection": BodyViewSelectionOutput,
    "camera_alignment": CameraAlignmentOutput,
    "court_calibration": CourtCalibrationOutput,
    "court_detection": CourtKPResult,
    "court_side": CourtSideOutput,
    "event_detection": EventDetectionResult,
    "external_ball_camera_geometry": CameraAlignmentOutput,
    "external_ball_positions": BallPositionObservations,
    "gvhmr": GVHMROutput,
    "hmr2_features": HMR2FeaturesOutput,
    "multiview_pose": FramePoseCandidates,
    "multiview_scene_inputs": FrozenInputs,
    "multiview_tracking": PoseTracks,
    "person_appearance_features": PersonAppearanceFeaturesOutput,
    "person_detection": PersonDetectionOutput,
    "person_pose_features": PersonPoseFeaturesOutput,
    "person_tracking": PersonTrackingOutput,
    "player_association": PlayerIdentitiesOutput,
    "player_selection": PlayerSelectionOutput,
    "player_triangulation": PlayerTriangulationOutput,
    "pose_estimation": ObjectObservations,
    "scene_assembly": SceneResult,
}
PIPELINE_IDENTITY = set("component schema version implementation component_class assembler assembler_version "
                        "settings dependencies scope source_sha256".split())
EXTERNAL_BALL_IDENTITY = set("schema source_sha256 code_sha256 clip_manifest_sha256 external_positions_sha256 geometry "
                             "camera_alignment court_calibration previous_scene_assembly previous_scene_export "
                             "previous_pointer_sha256 players triangulation node dependencies".split())


def writer_metadata(node, descriptor):
    identity = descriptor["identity"]
    if node == "multiview_scene_inputs":
        return {"recipe", "pins", "adapter_settings"}, {"origin", "recipe", "code_commit"}
    if node == "multiview_pose":
        provenance = {"observations", "court_side", "config"}
        return {"schema", "version", "source_sha256", "implementation"} | provenance, provenance
    if node == "multiview_tracking":
        provenance = {"frame_pose_candidates", "config", "selection_region"}
        if "fragment_integration" in identity:
            provenance |= {"slot_solver", "observation_reassignment", "fragment_integration"}
        if "appearance" in identity:
            provenance.add("appearance")
        return {"schema", "version", "source_sha256", "implementation"} | provenance, provenance
    if identity.get("schema") == "external_ball_update_v1":
        return EXTERNAL_BALL_IDENTITY, {"origin", "execution", "geometry"}
    if node == "event_detection":
        return {"component", "schema", "version", "implementation", "settings", "source_sha256",
                "dependencies", "base_export_sha256"}, {"origin", "execution"}
    return PIPELINE_IDENTITY, {"origin", "implementation", "code_commit"}


def text_entries(value, field=()):
    if isinstance(value, str):
        yield field, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield (*field, str(key)), str(key)
            yield from text_entries(item, (*field, str(key)))
    elif isinstance(value, list):
        for item in value:
            yield from text_entries(item, (*field, "[]"))


def scan_documents(root):
    documents = Counter()
    hits = Counter()
    scene_dirs = [root / "scene", *sorted((root / "clips").glob("clip_*/scene"))]
    paths = [root / "manifest.json", *(path for directory in scene_dirs for path in directory.rglob("*"))]
    for path in paths:
        if path.suffix not in {".json", ".yaml", ".yml"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            obj = yaml.safe_load(text)
        documents[path.suffix] += 1
        for field, value in text_entries(obj):
            if "event_evidence" in field and field[-1] in {"notes", "reason", "recheck_notes"}:
                value = ANNOTATION_ROUND.sub("", value)
            if LEGACY_TEXT.search(value):
                hits[(path.relative_to(root).as_posix(), ".".join(field[:-1]))] += 1
    if hits:
        raise ValueError(f"Dataset/release names or absolute paths at {sorted(hits)[:12]}")
    return {"document_counts": dict(documents), "legacy_entries": 0}


def writer_fields():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        prepare_artifact(root, "sample", {}, ArtifactCodec(dict), schema="sample", version=1,
                         source_key="0" * 64, identity={}, dependencies={}, provenance={})
        envelope = set(json.loads((root / "sample.json").read_bytes()))
    expressions = ast.walk(ast.parse(inspect.getsource(read_inputs)))
    for expr in expressions:
        if not isinstance(expr, ast.Dict):
            continue
        keys = {key.value for key in expr.keys if isinstance(key, ast.Constant)}
        if {"legacy_scene", "legacy_index_sha256"} <= keys:
            return envelope, keys
    raise ValueError("The current multiview scene input writer does not describe legacy pins")


def component_references(value):
    if isinstance(value, dict):
        if value.keys() >= REF_FIELDS and value["path"].startswith("components/"):
            yield value
        else:
            for item in value.values():
                yield from component_references(item)
    elif isinstance(value, list):
        for item in value:
            yield from component_references(item)


def audit(match):
    inventory = read_match_inventory(match)
    envelope, pins_keys = writer_fields()
    outputs = Counter()
    differences = Counter()
    payload_keys = {}
    pins_count = 0
    for clip_id, row in inventory.clips.items():
        index_path = inventory.layout.root / row["scene"]["path"]
        root = index_path.parent
        index = inventory.read_json(index_path)
        marker = inventory.read_json(root / "annotation.json")
        config = inventory.read_json(root / marker["pipeline_config"])
        if (set(config) != {"schema", "schema_version", "path_roots", "settings"}
                or config["schema"] != "tennis_scene.pipeline_config" or config["schema_version"] != 1):
            raise ValueError(f"{clip_id}: pipeline configuration differs from the current writer")
        name = inventory.layout.clip_name(clip_id)
        annotation_sha = inventory.verify_file(inventory.layout.ball_events_json(name))
        metadata_path = root / index["exports"]["scene"]["files"]["metadata"]["path"]
        exported = inventory.read_json(metadata_path)
        if exported["ball_events"]["provenance"]["annotation_sha256"] != annotation_sha:
            raise ValueError(f"{clip_id}: export refers to a different event annotation")
        pending = list(component_references(index))
        verified = {}
        while pending:
            ref = pending.pop()
            path = ref["path"]
            if path in verified:
                if verified[path] != ref:
                    raise ValueError(f"{clip_id}: component references disagree at {path}")
                continue
            desc = read_component_descriptor(root, ref, node=None, source_sha256=index["source_sha256"])
            if (inventory.reference(root / path)["sha256"] != ref["sha256"]
                    or document_digest(desc["identity"]) != ref["execution_key"]
                    or document_digest({key: val for key, val in desc.items() if key != "artifact_id"}) != ref["artifact_id"]):
                raise ValueError(f"{clip_id}: inconsistent component identity at {path}")
            for name, array in desc["arrays"].items():
                if inventory.reference((root / path).parent / name)["sha256"] != array["sha256"]:
                    raise ValueError(f"{clip_id}: component array differs at {path}")
            verified[path] = ref
            pending.extend(component_references(desc))
            node = desc["node"].split("/")[0]
            outputs[node] += 1
            declared = fields(OUTPUT_TYPES[node])
            allowed = {field.name for field in declared}
            required = {field.name for field in declared if not field.metadata.get("artifact_optional")}
            actual = set(desc["payload"])
            payload_keys[node] = {"required": sorted(required), "optional": sorted(allowed - required)}
            identity, provenance = writer_metadata(node, desc)
            current_provenance = provenance - {"code_commit"}
            for section, missing, extra in (
                ("descriptor", envelope - desc.keys(), desc.keys() - envelope),
                ("payload", required - actual, actual - allowed),
                ("identity", identity - desc["identity"].keys(), desc["identity"].keys() - identity),
                ("provenance", current_provenance - desc["provenance"].keys(), desc["provenance"].keys() - provenance),
            ):
                if missing or extra:
                    differences[node, section, tuple(sorted(missing)), tuple(sorted(extra))] += 1
            if node == "event_detection" and (
                desc["identity"]["settings"]["annotation_sha256"] != annotation_sha
                or desc["payload"]["metadata"]["ball_events"]["provenance"]["annotation_sha256"] != annotation_sha
            ):
                raise ValueError(f"{clip_id}: event detection refers to a different event annotation")
            if node == "multiview_scene_inputs":
                pins = desc["identity"]["pins"]
                if (pins.keys() != pins_keys or pins != desc["payload"]["pins"]
                        or pins["source_sha256"] != index["source_sha256"]
                        or pins["legacy_scene"] == index["artifacts"]["scene_assembly"]):
                    raise ValueError(f"{clip_id}: saved multiview input pins differ from the current writer")
                pins_count += 1
        written = {path.relative_to(root).as_posix() for path in (root / "components").glob("*/*/*.json")}
        if written != verified.keys():
            raise ValueError(f"{clip_id}: component store files and dependency references differ")
    return {
        **scan_documents(match),
        "multiview_inputs_matching": pins_count,
        "pipeline_configs_matching": len(inventory.clips),
        "pin_keys": sorted(pins_keys),
        "writer_descriptor_keys": sorted(envelope),
        "components": dict(outputs),
        "writer_payload_fields": payload_keys,
        "writer_key_differences": [
            {"component": role, "section": section, "missing": missing, "extra": extra, "count": count}
            for (role, section, missing, extra), count in sorted(differences.items())
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.match), sort_keys=True))
