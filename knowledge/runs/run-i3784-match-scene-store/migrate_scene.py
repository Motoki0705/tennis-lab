"""Move the selected reconstruction and its observed inputs into a match store."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.match_layout import MatchLayout, match_lock
from src.tennis_scene.pipeline.orchestration.dataset_publication import (
    scene_array_manifest,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.scene_index import (
    COMPONENT_SCHEMA,
    COMPONENT_VERSION,
    SCENE_INDEX_SCHEMA,
    SCENE_INDEX_VERSION,
)
from src.tennis_scene.player_identity.sidecars import load_player_identity_sidecars
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_FIELDS
from src.utils.io import write_json_atomic

RETIRED_BASES = {"legacy_scene", "previous_scene_assembly", "previous_scene_export"}
REF_FIELDS = {"artifact_id", "execution_key", "path", "schema", "sha256", "version"}
RELEASE_NAME = re.compile(r"multiview-v[0-9]+(?:-identity)?|\b[vV][1-6]\b")
CLIP_MEDIA = re.compile(r"(?:^|/)clips/(clip_[0-9]+)/media/(cam[0-9]+\.mp4)$")


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def encoded(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def pinned_json(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return json.loads(raw)


def relative_component(ref):
    parts = Path(ref["path"]).parts
    return Path(*parts[parts.index("components"):]).as_posix()


def historical_digests(value):
    if isinstance(value, dict):
        if "sha256" in value and "path" in value:
            return value["sha256"]
        return {key: historical_digests(item) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class Sources:
    release: Path
    observations: Path
    candidates: Path
    index: dict

    def descriptor(self, name, video, release_scene, ref):
        relative = relative_component(ref)
        origin, digest = self.index[f"{name}/{relative}"]
        if digest != ref["sha256"]:
            raise ValueError(f"{name}: known source reference digest changed")
        if origin == "release":
            base = release_scene
        elif origin == "observations":
            base = self.observations / video / "clips" / name / "annotations/tennis_scene"
        elif origin.startswith("candidates:"):
            base = self.candidates / origin.split(":", 1)[1] / video / name
        else:
            raise ValueError(f"{name}: unsupported selected component source ({origin})")
        path = base / relative
        return path, pinned_json(path, digest)


class CopyAssets:
    def __init__(self, preview):
        self.preview = preview
        self.destinations = {}
        self.counts = Counter()

    def put(self, source, target, digest):
        if not source.is_file() or source.is_symlink():
            raise ValueError(f"Missing regular source array: {source.name}")
        if self.preview:
            self.counts["planned"] += 1
            return
        other = self.destinations.get(digest)
        if other is not None:
            os.link(other, target)
            self.counts["deduplicated"] += 1
        elif source.stat().st_dev == target.parent.stat().st_dev:
            os.link(source, target)
            self.counts["same_device"] += 1
        else:
            expected_size = source.stat().st_size
            shutil.copyfile(source, target)
            if target.stat().st_size != expected_size or file_sha(target) != digest:
                raise ValueError(f"Copied bytes changed for {target.name}")
            self.counts["copied"] += 1
        self.destinations[digest] = target


class ClipConversion:
    def __init__(self, layout, row, sources, work, copies, shared_map):
        self.layout, self.row, self.sources = layout, row, sources
        self.work, self.copies, self.shared_map = work, copies, shared_map
        self.video, self.name = row["clip_id"].split("/")
        self.clip_id = layout.clip_id(self.name)
        path = sources.release / row["scene"]["path"]
        self.release_index = pinned_json(path, row["scene"]["sha256"])
        self.release_scene = path.parent
        self.clip = json.loads(layout.clip_json(self.name).read_bytes())
        self.annotation_path = layout.ball_events_json(self.name)
        raw = self.annotation_path.read_bytes()
        self.annotation = json.loads(raw)
        self.annotation_sha = sha256(raw).hexdigest()
        self.source = {
            "clip_id": self.clip_id,
            "videos": [
                {**video, "path": layout.relative(layout.clip_video(self.name, video["camera_id"]))}
                for video in self.release_index["source"]["videos"]
            ],
        }
        if (self.annotation["clip_id"] != self.clip_id
                or self.annotation["media_sha256"] != {v["camera_id"]: v["sha256"] for v in self.source["videos"]}):
            raise ValueError(f"{self.name}: match event annotations and published media disagree")
        self.source_sha = document_digest(self.source)
        self.nodes = {}
        self.refs = {}
        self.descriptors = {}
        self.visiting = set()

    def text(self, value):
        media = CLIP_MEDIA.search(value)
        if media and value.startswith("/"):
            if media[1] != self.name:
                raise ValueError(f"{self.name}: component names another clip's media")
            return f"clips/{media[1]}/media/{media[2]}"
        if value.startswith("/"):
            parts = Path(value).parts
            for root in ("ckpt", "third_party", "tensorrt"):
                if root in parts:
                    suffix = parts[parts.index(root):]
                    if root == "tensorrt":
                        suffix = tuple(item for item in suffix if not re.search(r"(?:^|-)v[0-9]+$", item))
                    return Path(*suffix).as_posix()
            raise ValueError(f"{self.name}: unsupported absolute {Path(value).suffix} reference")
        if value in self.shared_map:
            return self.shared_map[value]
        return (
            RELEASE_NAME.sub("published reconstruction", value)
            .replace("meiji_4cam/video_000", self.layout.match_id)
            .replace("meiji_4cam", self.layout.match_id)
            .replace("video_000", self.layout.match_id)
            .replace("src.tennis_scene.meiji_v6.reconstruction.PinnedHMR2", "hmr2_cached_features")
        )

    def relocate(self, value):
        if isinstance(value, dict):
            if value.keys() >= REF_FIELDS and "components" in Path(value["path"]).parts:
                return self.component(value)
            result = {}
            for key, item in value.items():
                if key in RETIRED_BASES:
                    result[key + "_checksums"] = historical_digests(item)
                else:
                    result[self.text(key)] = self.relocate(item)
            return result
        if isinstance(value, list):
            return [self.relocate(item) for item in value]
        if isinstance(value, str):
            return self.text(value)
        return value

    def annotation_provenance(self, metadata):
        events = metadata.get("ball_events")
        if events is not None:
            provenance = events["provenance"]
            provenance["source_annotation_sha256"] = provenance["annotation_sha256"]
            provenance["annotation_sha256"] = self.annotation_sha
            if "source_v1_annotation_sha256" in provenance:
                provenance["initial_annotation_sha256"] = provenance.pop("source_v1_annotation_sha256")
        return metadata

    def component(self, ref):
        key = (relative_component(ref), ref["sha256"])
        if key in self.refs:
            return self.refs[key]
        if key in self.visiting:
            raise ValueError(f"{self.name}: cycle in the component references")
        self.visiting.add(key)
        path, incoming = self.sources.descriptor(self.name, self.video, self.release_scene, ref)
        node = incoming["node"]
        if node in self.nodes:
            raise ValueError(f"{self.name}: multiple active artifacts for {node}")
        old = dict(incoming)
        old.pop("artifact_id")
        old.pop("execution_key")
        out = self.relocate(old)
        out["schema"] = COMPONENT_SCHEMA
        out["schema_version"] = COMPONENT_VERSION
        out["source_sha256"] = self.source_sha
        if node == "multiview_scene_inputs":
            pins = out["payload"]["pins"]
            out["dependencies"].update({
                **self.relocate(self.row["upstream"]["observations"]),
                **self.relocate(self.row["upstream"]["appearance"]),
                **{port: pins[port] for port in ("alignment", "ball", "candidates", "tracking")},
            })
        if node == "multiview_pose":
            out["dependencies"].update(out["provenance"]["observations"])
        if node == "multiview_tracking":
            out["dependencies"]["candidates"] = out["provenance"]["frame_pose_candidates"]
        out["identity"].update(source_sha256=self.source_sha, dependencies=out["dependencies"])
        out["provenance"]["original_artifact_sha256"] = ref["sha256"]
        out["provenance"]["original_artifact_id"] = ref["artifact_id"]
        payload = out["payload"]
        if node == "event_detection":
            out["identity"]["settings"]["annotation_sha256"] = self.annotation_sha
            out["identity"]["settings"]["annotation_file"] = self.layout.relative(self.annotation_path)
            self.annotation_provenance(payload["metadata"])
            evidence = payload["event_evidence"]
            for key, annotation_key in (
                ("events", "events"), ("excluded_events", "excluded_events"), ("unlabelable", "unlabelable"),
            ):
                seen = {item.get("id", i): item for i, item in enumerate(evidence[key])}
                new = {item.get("id", i): item for i, item in enumerate(self.annotation[annotation_key])}
                if seen != new:
                    raise ValueError(f"{self.name}: detailed event evidence changed ({key})")
            evidence["notes"] = self.annotation.get("notes", "")
        out["execution_key"] = document_digest(out["identity"])
        artifact_id = document_digest(out)
        out["artifact_id"] = artifact_id
        component = node.split("/")[0]
        relative = Path("components") / component / artifact_id / f"{component}.json"
        target = self.work / relative
        raw = encoded(out)
        if not self.copies.preview:
            target.parent.mkdir(parents=True)
            target.write_bytes(raw)
        for name, info in out["arrays"].items():
            if Path(name).name != name:
                raise ValueError(f"{self.name}: invalid array filename")
            self.copies.put(path.parent / name, target.parent / name, info["sha256"])
        reference = {
            "artifact_id": artifact_id, "path": relative.as_posix(), "sha256": sha256(raw).hexdigest(),
            "schema": out["output_schema"], "version": out["output_version"],
            "execution_key": out["execution_key"],
        }
        self.nodes[node] = reference
        self.descriptors[node] = out
        self.refs[(relative_component(ref), ref["sha256"])] = reference
        self.visiting.remove((relative_component(ref), ref["sha256"]))
        return reference

    def inventory(self):
        for ref in self.release_index["artifacts"].values():
            self.component(ref)
        adopted = self.release_index["exports"]["scene"]["files"]
        metadata = pinned_json(self.release_scene / adopted["metadata"]["path"], adopted["metadata"]["sha256"])
        metadata.pop("player_identities")
        return (
            {"schema": SCENE_INDEX_SCHEMA, "schema_version": SCENE_INDEX_VERSION,
             "source": self.source, "source_sha256": self.source_sha, "revision": 1, "artifacts": self.nodes},
            self.annotation_provenance(self.relocate(metadata)),
            self.release_scene / adopted["scene"]["path"],
        )


def shared_court(layout, args, folder):
    """Relocate the published court bundle and drift inputs without re-estimation."""
    old, drift = args.court, args.court_drift
    manifest = pinned_object(old, args.court_digest)
    drift_manifest = pinned_object(drift, args.drift_digest)
    relocated = {}
    court_dir, drift_dir = folder / "court", folder / "court_drift"

    def scope(data):
        return json.loads(json.dumps(data).replace("meiji_4cam", layout.match_id).replace("video_000", layout.match_id))

    def publish(target, original, value):
        value["schema"] = value["schema"].removesuffix("_v1")
        value["schema_version"] = 1
        digest = document_digest(value)
        relocated[original] = digest
        write_json_atomic(target / "objects" / f"{digest}.json", value)
        return digest

    for camera, old_digest in manifest["cameras"].items():
        manifest["cameras"][camera] = publish(court_dir, old_digest, scope(pinned_object(old, old_digest)))
    current = publish(court_dir, args.court_digest, scope(manifest))
    for camera, old_digest in drift_manifest["cameras"].items():
        doc = scope(pinned_object(drift, old_digest))
        doc["base_camera_digest"] = manifest["cameras"][camera]
        drift_manifest["cameras"][camera] = publish(drift_dir, old_digest, doc)
    drift_manifest["base_bundle_digest"] = current
    drift_digest = publish(drift_dir, args.drift_digest, drift_manifest)
    from src.tennis_scene.pipeline.video_court.diagnostics import (
        DriftReference,
        load_video_drift,
    )
    from src.tennis_scene.pipeline.video_court.store import VideoCourtStore
    load_video_drift(VideoCourtStore(court_dir).load(current), DriftReference(drift_dir, drift_digest))
    write_json_atomic(folder / "court.json", {
        "schema_version": 1, "court": current, "drift": drift_digest,
    })
    return relocated


def pinned_object(root, digest):
    document = json.loads((root / "objects" / f"{digest}.json").read_bytes())
    if document_digest(document) != digest:
        raise ValueError("Shared court object checksum mismatch")
    return document


def copy_export(source, target, scene_ids, rows, scores, frames, metadata):
    """Copy non-identity NPY members as bytes and record both sides' digests."""
    target.parent.mkdir(parents=True)
    fields = set(PLAYER_IDENTITY_FIELDS)
    index = np.asarray([scene_ids["registry_ids"].index(row["global_player_id"])
                        if row["global_player_id"] else -1 for row in rows], np.int32)
    arrays = {
        "player_global_id_index": index,
        "player_frame_global_id_index": np.repeat(index[:, None], frames, axis=1),
        "player_identity_status": np.asarray([scene_ids["statuses"].index(row["status"]) for row in rows], np.uint8),
        "player_identity_score": np.asarray([score["score"] for score in scores], np.float32),
        "player_identity_margin": np.asarray([score["margin"] for score in scores], np.float32),
    }
    evidence = {}
    with ZipFile(source) as before, ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=1) as after:
        names = before.namelist()
        if len(names) != len(set(names)) or not {f"{key}.npy" for key in fields} <= set(names):
            raise ValueError("Unexpected source archive identity members")
        with before.open("player_track_ids.npy") as track_member:
            if np.load(track_member, allow_pickle=False).tolist() != [row["player_track_id"] for row in rows]:
                raise ValueError("Automatic identity track axis differs from the preserved track IDs")
        for member in names:
            if member.removesuffix(".npy") in fields:
                continue
            digest = sha256()
            with before.open(member) as input_stream, after.open(member, "w", force_zip64=True) as output_stream:
                while block := input_stream.read(4 * 1024**2):
                    digest.update(block)
                    output_stream.write(block)
            evidence[member] = {"published_sha256": digest.hexdigest()}
        for key, arr in arrays.items():
            with after.open(f"{key}.npy", "w") as stream:
                np.lib.format.write_array(stream, arr, allow_pickle=False)
    with ZipFile(target) as after:
        for member, proof in evidence.items():
            with after.open(member) as stream:
                proof["relocated_sha256"] = file_digest(stream, "sha256").hexdigest()
            if proof["relocated_sha256"] != proof["published_sha256"]:
                raise ValueError(f"Export member changed: {member}")
    target.with_suffix(".metadata.json").write_bytes(encoded({**metadata, "player_identities": scene_ids}))
    return evidence


def sidecars(args, layout, folder):
    links = pinned_json(args.automatic_links / "player_identity_links.json", args.links_sha256)
    registry = pinned_json(args.automatic_links / "identity_registry.json", links["identity_registry_sha256"])
    gallery = pinned_json(args.automatic_links / "identity_gallery.json", links["identity_gallery_sha256"])
    scores = json.loads(args.scores.read_bytes())
    if (scores["decision_scores_sha256"] != links["decision_scores_sha256"]
            or document_digest(scores["clips"]) != links["decision_scores_sha256"]):
        raise ValueError("Automatic decision scores disagree with the published links")
    for data in (links, registry, gallery):
        data["schema"] = data["schema"].removesuffix(".v1")
        data["identity_scope"] = layout.match_id
        data.pop("identity_inputs_sha256")
        data.pop("tracking_sha256")
    links["anchor_clip_id"] = layout.clip_id(links["anchor_clip_id"].split("/")[1])
    for link in links["links"]:
        clip = link["clip_id"]
        score = scores["clips"][clip][link["local_player_index"]]
        if (link["player_track_id"], link["global_player_id"], link["reason"]) != (
            score["track_id"], score["global_player_id"], score["reason"]
        ):
            raise ValueError("Automatic sidecar decision scores are bound to other links")
        link["clip_id"] = layout.clip_id(clip.split("/")[1])
    links["identity_registry_sha256"] = sha256(encoded(registry)).hexdigest()
    links["identity_gallery_sha256"] = sha256(encoded(gallery)).hexdigest()
    links["original_links_sha256"] = args.links_sha256
    scores = {layout.clip_id(key.split("/")[1]): value for key, value in scores["clips"].items()}
    links["decision_scores_sha256"] = document_digest(scores)
    digest = sha256(encoded(links)).hexdigest()
    sidecar_path = folder / "player_identity" / digest
    sidecar_path.mkdir(parents=True)
    for name, data in (("identity_registry", registry), ("identity_gallery", gallery), ("player_identity_links", links)):
        (sidecar_path / f"{name}.json").write_bytes(encoded(data))
    loaded = load_player_identity_sidecars(
        sidecar_path / "identity_registry.json", sidecar_path / "player_identity_links.json",
        registry_sha256=links["identity_registry_sha256"], links_sha256=digest,
    )
    return loaded, scores


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("match", "release", "observations", "candidates", "court", "court-drift",
                 "automatic-links", "scores", "source-inventory", "evidence"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("manifest-sha256", "court-digest", "drift-digest", "links-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args()


def run(args):
    layout = MatchLayout(args.match.resolve(strict=True))
    release = pinned_json(args.release / "manifest.json", args.manifest_sha256)
    sources = Sources(args.release, args.observations, args.candidates, json.loads(args.source_inventory.read_bytes()))
    clips = {row["clip_id"].split("/")[1]: row for row in release["clips"]}
    if set(clips) != set(layout.clip_names()):
        raise ValueError("Published and match clip inventories differ")
    if layout.shared_scene_dir.exists() or any(layout.clip_scene_dir(name).exists() for name in clips):
        raise FileExistsError("Use a match with no adopted scene store")
    copies = CopyAssets(preview=not args.apply)
    evidence = {}
    court_sides = {}
    with TemporaryDirectory(dir=layout.root if args.apply else args.evidence.parent) as directory:
        stage = Path(directory)
        shared_dir = stage / "shared"
        shared = shared_court(layout, args, shared_dir)
        links, scores = sidecars(args, layout, shared_dir)
        for name, row in clips.items():
            worker = ClipConversion(layout, row, sources, stage / name, copies, shared)
            index, metadata, archive = worker.inventory()
            clip_id = worker.clip_id
            court_sides[clip_id] = {
                "decision": worker.descriptors["multiview_pose"]["provenance"]["court_side"],
                "alignment": worker.nodes[worker.descriptors["multiview_scene_inputs"]["payload"]["pins"]["alignment"]["path"].split("/")[1]],
            }
            scene_rows = links.per_clip[clip_id]
            scene_ids = {
                key: links.links[key] for key in
                ("identity_scope", "registry_version", "registry_ids", "source", "method", "margin_kind", "statuses")
            }
            scene_ids.update(version=1, per_player=scene_rows, links_manifest_sha256=links.links_sha256)
            if copies.preview:
                evidence[clip_id] = {"active_components": len(index["artifacts"])}
                continue
            config = {
                "schema_version": 1,
                "source_manifest_sha256": args.manifest_sha256,
                "settings": {key: desc["identity"].get("settings", {}) for key, desc in sorted(worker.descriptors.items())},
            }
            config_bytes = encoded(config)
            config_path = Path("configs") / f"{sha256(config_bytes).hexdigest()}.yaml"
            (worker.work / config_path).parent.mkdir()
            (worker.work / config_path).write_bytes(config_bytes)
            export_id = document_digest({"event_detection": worker.nodes["event_detection"], "player_identities": links.links_sha256})
            destination = worker.work / "exports" / export_id / "scene.npz"
            arrays = copy_export(
                archive, destination, scene_ids, scene_rows, scores[clip_id], worker.clip["num_frames"], metadata,
            )
            files = {"scene": destination, "metadata": destination.with_suffix(".metadata.json")}
            index["exports"] = {"scene": {
                "inputs": {"event_detection": worker.nodes["event_detection"]},
                "files": {key: {"path": path.relative_to(worker.work).as_posix(), "sha256": file_sha(path)}
                          for key, path in files.items()},
            }}
            write_json_atomic(worker.work / "scene.json", index)
            result = load_scene_result(worker.work)
            links.validate_scene(clip_id, result)
            marker = {
                "version": 1, "clip_id": clip_id, "generator": "src.tennis_scene",
                "scene_index": "scene.json", "scene_result": destination.relative_to(worker.work).as_posix(),
                "pipeline_config": config_path.as_posix(), "scene_schema_version": result.schema_version,
                "clip_manifest_sha256": file_sha(layout.clip_json(name)),
                "media_sha256": {video["camera_id"]: video["sha256"] for video in worker.source["videos"]},
                "arrays": scene_array_manifest(result), "result_status": metadata["status"],
                "validity_statistics": metadata["validity_statistics"],
                "publication_identity_sha256": document_digest(config),
                "player_identity_links_sha256": links.links_sha256,
            }
            write_json_atomic(worker.work / "annotation.json", marker)
            evidence[clip_id] = {"active_components": len(index["artifacts"]), "arrays": arrays, "identity_rows": len(scene_rows)}
            print(f"Verified {clip_id}", flush=True)
        if args.apply:
            write_json_atomic(shared_dir / "court_side.json", {
                "schema": "tennis_scene.match_court_side", "schema_version": 1, "clips": court_sides,
            })
            with match_lock(layout):
                destinations = {stage / name: layout.clip_scene_dir(name) for name in clips}
                destinations[shared_dir] = layout.shared_scene_dir
                if any(path.exists() for path in destinations.values()):
                    raise FileExistsError("A scene store appeared during migration")
                published = []
                try:
                    for source, target in destinations.items():
                        source.rename(target)
                        published.append((target, source))
                except BaseException:
                    for target, source in reversed(published):
                        target.rename(source)
                    raise
    write_json_atomic(args.evidence, {"clips": evidence, "copies": dict(copies.counts), "applied": args.apply})
    print(json.dumps({"clips": len(evidence), "copies": copies.counts, "applied": args.apply}))


if __name__ == "__main__":
    run(parse_args())
