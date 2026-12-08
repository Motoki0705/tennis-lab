"""Move the selected reconstruction and its observed inputs into a match store."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cached_property
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from audit_migrated_store import audit

from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.ball_positions import read_ball_positions
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout, match_lock
from src.tennis_scene.match_manifest import generate_match_manifest, read_match_inventory
from src.tennis_scene.pipeline.orchestration.dataset_publication import (
    scene_array_manifest,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.saved_configuration import pipeline_config_bytes
from src.tennis_scene.pipeline.storage.scene_index import (
    COMPONENT_SCHEMA,
    COMPONENT_VERSION,
    SCENE_INDEX_SCHEMA,
    SCENE_INDEX_VERSION,
)
from src.tennis_scene.player_identity.sidecars import load_player_identity_sidecars
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_FIELDS
from src.utils.atomic_rename import RENAME_EXCHANGE, RENAME_NOREPLACE, renameat2
from src.utils.io import sync_directory, write_json_atomic

RETIRED_BASES = {"legacy_scene", "previous_scene_assembly", "previous_scene_export"}
REF_FIELDS = {"artifact_id", "execution_key", "path", "schema", "sha256", "version"}
RELEASE_NAME = re.compile(r"multiview-v[0-9]+(?:-identity)?")
CLIP_MEDIA = re.compile(r"(?:^|/)clips/(clip_[0-9]+)/media/(cam[0-9]+\.mp4)$")
INPUT_PINS = frozenset({
    "recipe", "source_sha256", "legacy_index_sha256", "legacy_scene", "alignment", "ball", "calibration",
    "tracking", "candidates", "observations", "external_ball", "players_per_side",
})
RETIRED_PIN = "meiji_v6_binding_version"
REPLACEMENT_WRITE_LIMIT = 5_000_000_000
INVENTORY_WRITE_ALLOWANCE = 16_000_000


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

    def observation_store(self, name, video):
        return self.observations / video / "clips" / name / "annotations/tennis_scene"

    def verify_legacy_scene(self, name, video, pins):
        store = self.observation_store(name, video)
        adopted = json.loads((store / "scene.json").read_bytes())
        revision = adopted["multiview_scene_publication"]
        if not re.fullmatch(r"[0-9a-f]{64}", revision):
            raise ValueError(f"{name}: invalid historical publication identifier")
        receipt = json.loads((store / "updates/multiview_scene" / f"{revision}.json").read_bytes())
        before_raw = receipt["before"]["scene.json"].encode()
        before = json.loads(before_raw)
        ref = pins["legacy_scene"]
        if (sha256(before_raw).hexdigest() != pins["legacy_index_sha256"]
                or before["source_sha256"] != pins["source_sha256"]
                or before["artifacts"]["scene_assembly"] != ref
                or before["exports"]["scene"]["inputs"] != {"scene_assembly": ref}):
            raise ValueError(f"{name}: historical scene input is not proven by the publication receipt")

    def descriptor(self, name, video, release_scene, ref):
        relative = relative_component(ref)
        origin, digest = self.index[f"{name}/{relative}"]
        if digest != ref["sha256"]:
            raise ValueError(f"{name}: known source reference digest changed")
        if origin == "release":
            base = release_scene
        elif origin == "observations":
            base = self.observation_store(name, video)
        elif origin.startswith("candidates:"):
            base = self.candidates / origin.split(":", 1)[1] / video / name
        else:
            raise ValueError(f"{name}: unsupported selected component source ({origin})")
        path = base / relative
        return path, pinned_json(path, digest)


class CopyAssets:
    def __init__(self, preview, destinations, device, write_limit):
        self.preview = preview
        self.destinations = destinations
        self.device = device
        self.write_limit = write_limit
        self.counts = Counter()
        self.new_files = Counter()
        self.new_bytes = Counter()

    def charge(self, kind, size, count=1):
        if self.write_limit is not None and sum(self.new_bytes.values()) + size > self.write_limit:
            raise ValueError("The planned store writes exceed the replacement byte limit")
        self.new_files[kind] += count
        self.new_bytes[kind] += size

    def bytes(self, target, raw, *, preview_file=False):
        digest = sha256(raw).hexdigest()
        other = self.destinations.get(digest)
        if other is None:
            self.charge(target.suffix, len(raw))
        else:
            self.counts["reused_documents"] += 1
        if not self.preview or preview_file:
            target.parent.mkdir(parents=True, exist_ok=True)
            if not self.preview and other is not None:
                os.link(other, target)
            else:
                target.write_bytes(raw)
        self.destinations[digest] = target
        return digest

    def json(self, target, data, *, preview_file=False):
        return self.bytes(target, encoded(data), preview_file=preview_file)

    def put(self, source, target, digest):
        if not source.is_file() or source.is_symlink():
            raise ValueError(f"Missing regular source data: {source.name}")
        other = self.destinations.get(digest)
        source_stat = source.stat()
        if not self.preview:
            target.parent.mkdir(parents=True, exist_ok=True)
        if other is not None:
            if not self.preview:
                os.link(other, target)
            self.counts["deduplicated"] += 1
        elif source_stat.st_dev == self.device:
            if not self.preview:
                os.link(source, target)
            self.counts["same_device"] += 1
        else:
            self.charge(target.suffix, source_stat.st_size)
            if not self.preview:
                shutil.copyfile(source, target)
                if target.stat().st_size != source_stat.st_size or file_sha(target) != digest:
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
        self.by_path = {}
        self.descriptors = {}
        self.visiting = set()
        self.input_proof = None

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

    def input_pins(self, old, relocated):
        original = old["identity"]["pins"]
        if (old["payload"]["pins"] != original or original.keys() != INPUT_PINS | {RETIRED_PIN}
                or original[RETIRED_PIN] != 1):
            raise ValueError(f"{self.name}: unsupported original pins")
        self.sources.verify_legacy_scene(self.name, self.video, original)
        pins = {key: relocated["payload"]["pins"][key] for key in sorted(INPUT_PINS - {"legacy_scene"})}
        pins["source_sha256"] = self.source_sha
        pins["legacy_scene"] = self.component(original["legacy_scene"])
        relocated["identity"] = {
            "recipe": pins["recipe"], "pins": pins,
            "adapter_settings": relocated["identity"]["adapter_settings"],
        }
        relocated["payload"]["pins"] = pins
        self.input_proof = {
            "verified_historical_index_sha256": original["legacy_index_sha256"],
            "legacy_scene_sha256_before": original["legacy_scene"]["sha256"],
            "legacy_scene_after": pins["legacy_scene"],
            "original_pins": sorted(original), "match_pins": sorted(pins),
        }
        return pins

    @cached_property
    def ball_positions(self):
        return read_ball_positions(
            self.layout.ball_positions_json(self.name),
            ClipManifest.load(self.layout.clip_dir(self.name)),
            media_sha256={video["camera_id"]: video["sha256"] for video in self.source["videos"]},
        )

    def recover_position_mask(self, directory, descriptor):
        """Materialize the saved annotation's position-presence field without replacing existing arrays."""
        positions = self.ball_positions
        payload = descriptor["payload"]
        for field in ("camera_ids", "image_size", "input_files"):
            if payload[field] != list(getattr(positions, field)):
                raise ValueError(f"{self.name}: saved ball positions differ in {field}")
        for field in ("uv_px", "status", "reported_visibility"):
            saved = np.load(directory / payload[field]["array"], allow_pickle=False)
            current = getattr(positions, field)
            if saved.dtype != current.dtype or not np.array_equal(saved, current):
                raise ValueError(f"{self.name}: saved ball position array differs in {field}")
        name = f"array_{len(descriptor['arrays']):04d}.npy"
        mask = positions.position_present
        content = BytesIO()
        np.save(content, mask, allow_pickle=False)
        raw = content.getvalue()
        descriptor["arrays"][name] = {
            "shape": list(mask.shape), "dtype": str(mask.dtype), "sha256": sha256(raw).hexdigest(),
        }
        payload.update(position_present={"array": name}, sha256=positions.sha256)
        descriptor["output_schema"] = "match_ball_positions"
        return name, raw

    def component(self, ref):
        key = (relative_component(ref), ref["sha256"])
        if key in self.refs:
            return self.refs[key]
        if key in self.visiting:
            raise ValueError(f"{self.name}: cycle in the component references")
        self.visiting.add(key)
        path, incoming = self.sources.descriptor(self.name, self.video, self.release_scene, ref)
        node = incoming["node"]
        old = dict(incoming)
        old.pop("artifact_id")
        old.pop("execution_key")
        out = self.relocate(old)
        out["schema"] = COMPONENT_SCHEMA
        out["schema_version"] = COMPONENT_VERSION
        out["source_sha256"] = self.source_sha
        if node == "multiview_scene_inputs":
            pins = self.input_pins(old, out)
            out["dependencies"].update({
                **self.relocate(self.row["upstream"]["observations"]),
                **self.relocate(self.row["upstream"]["appearance"]),
                **{port: pins[port] for port in ("alignment", "ball", "candidates", "tracking")},
            })
        if node == "multiview_pose":
            out["dependencies"].update(out["provenance"]["observations"])
        if node == "multiview_tracking":
            out["dependencies"]["candidates"] = out["provenance"]["frame_pose_candidates"]
        if out["identity"].get("schema") == "external_ball_update_v1":
            out["identity"]["external_positions_sha256"] = self.ball_positions.sha256
        added_array = self.recover_position_mask(path.parent, out) if node == "external_ball_positions" else None
        if node != "multiview_scene_inputs":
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
        digest = self.copies.bytes(target, encoded(out))
        for name, info in old["arrays"].items():
            if Path(name).name != name:
                raise ValueError(f"{self.name}: invalid array filename")
            self.copies.put(path.parent / name, target.parent / name, info["sha256"])
        if added_array is not None:
            name, raw = added_array
            self.copies.bytes(target.parent / name, raw)
        reference = {
            "artifact_id": artifact_id, "path": relative.as_posix(), "sha256": digest,
            "schema": out["output_schema"], "version": out["output_version"],
            "execution_key": out["execution_key"],
        }
        self.by_path[reference["path"]] = out
        self.refs[(relative_component(ref), ref["sha256"])] = reference
        self.visiting.remove((relative_component(ref), ref["sha256"]))
        if node == "multiview_scene_inputs":
            self.input_proof.update(original_component_sha256=ref["sha256"], match_component=reference)
        return reference

    def adopt(self, ref):
        descriptor = self.by_path[ref["path"]]
        node = descriptor["node"]
        if node in self.nodes:
            if self.nodes[node] != ref:
                raise ValueError(f"{self.name}: competing active components for {node}")
            return
        self.nodes[node] = ref
        self.descriptors[node] = descriptor
        for dependency in descriptor["dependencies"].values():
            self.adopt(dependency)

    def inventory(self):
        for ref in self.release_index["artifacts"].values():
            self.adopt(self.component(ref))
        adopted = self.release_index["exports"]["scene"]["files"]
        metadata = pinned_json(self.release_scene / adopted["metadata"]["path"], adopted["metadata"]["sha256"])
        metadata.pop("player_identities")
        return (
            {"schema": SCENE_INDEX_SCHEMA, "schema_version": SCENE_INDEX_VERSION,
             "source": self.source, "source_sha256": self.source_sha, "revision": 1, "artifacts": self.nodes},
            self.annotation_provenance(self.relocate(metadata)),
            self.release_scene / adopted["scene"]["path"],
        )


def shared_court(layout, args, folder, copies):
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
        copies.json(target / "objects" / f"{digest}.json", value, preview_file=True)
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
    copies.json(folder / "court.json", {
        "schema_version": 1, "court": current, "drift": drift_digest,
    }, preview_file=True)
    return relocated


def pinned_object(root, digest):
    document = json.loads((root / "objects" / f"{digest}.json").read_bytes())
    if document_digest(document) != digest:
        raise ValueError("Shared court object checksum mismatch")
    return document


def copy_export(source, target, scene_ids, rows, scores, frames):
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
    return evidence


def compare_export_members(source, target):
    evidence = {}
    with ZipFile(source) as before, ZipFile(target) as after:
        names = before.namelist()
        if len(names) != len(set(names)) or sorted(names) != sorted(after.namelist()):
            raise ValueError("The existing and published export inventories differ")
        for name in names:
            if name.removesuffix(".npy") in PLAYER_IDENTITY_FIELDS:
                continue
            with before.open(name) as source_stream, after.open(name) as target_stream:
                original = file_digest(source_stream, "sha256").hexdigest()
                relocated = file_digest(target_stream, "sha256").hexdigest()
            if original != relocated:
                raise ValueError(f"Reused export member changed: {name}")
            evidence[name] = {"published_sha256": original, "relocated_sha256": relocated}
    return evidence


def sidecars(args, layout, folder, copies):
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
    for name, data in (("identity_registry", registry), ("identity_gallery", gallery), ("player_identity_links", links)):
        copies.json(sidecar_path / f"{name}.json", data, preview_file=True)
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
    parser.add_argument("--replace-manifest-sha256")
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args()


def stage_inputs(original, target):
    def ignore(directory, names):
        relative = Path(directory).relative_to(original.root)
        if relative == Path("."):
            return {"scene", "manifest.json", "SHA256SUMS"}.intersection(names)
        return {"scene"}.intersection(names) if relative.parent == Path("clips") else set()

    shutil.copytree(original.root, target.root, copy_function=os.link, ignore=ignore)


def input_hashes(layout):
    return {
        layout.relative(path): file_sha(path)
        for directory in ("ai_annotation", "human_annotation", "evaluation")
        for path in sorted((layout.root / directory).rglob("*")) if path.is_file()
    }


def footprint(root):
    totals = Counter()
    inodes = set()
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        status = path.stat()
        totals["files"] += 1
        totals["logical_bytes"] += status.st_size
        if status.st_nlink == 1:
            totals["single_link_files"] += 1
            totals["single_link_bytes"] += status.st_size
        inode = (status.st_dev, status.st_ino)
        if inode not in inodes:
            totals["unique_inode_bytes"] += status.st_size
            inodes.add(inode)
    return dict(totals)


def evidence_destination(args, match):
    requested = args.evidence
    target = requested.resolve()
    input_dirs = (
        match.root, args.release, args.observations, args.candidates,
        args.court, args.court_drift, args.automatic_links,
    )
    if any(target.is_relative_to(directory.resolve()) for directory in input_dirs):
        raise ValueError("Migration evidence must be outside the match and source directories")
    if requested.is_symlink() or target.exists():
        raise FileExistsError("Migration evidence requires a new output file")
    return target


def write_evidence(target, value):
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / "evidence.json"
        write_json_atomic(staged, value)
        renameat2(staged, target, flags=RENAME_NOREPLACE)


def run(args):
    original = MatchLayout(args.match.resolve(strict=True))
    output = evidence_destination(args, original)
    release = pinned_json(args.release / "manifest.json", args.manifest_sha256)
    sources = Sources(args.release, args.observations, args.candidates, json.loads(args.source_inventory.read_bytes()))
    clips = {row["clip_id"].split("/")[1]: row for row in release["clips"]}
    if set(clips) != set(original.clip_names()):
        raise ValueError("Published and match clip inventories differ")
    existing = original.shared_scene_dir.exists() or any(original.clip_scene_dir(name).exists() for name in clips)
    if existing != bool(args.replace_manifest_sha256):
        raise FileExistsError("Use a match with no adopted scene store")
    previous = (read_match_inventory(original.root, manifest_sha256=args.replace_manifest_sha256)
                if existing else None)
    reusable = {} if previous is None else {
        digest: original.root / path for path, digest in previous.checksums.items()
        if "scene" in Path(path).parts
    }
    copies = CopyAssets(
        preview=not args.apply, destinations=reusable, device=original.root.stat().st_dev,
        write_limit=REPLACEMENT_WRITE_LIMIT if existing else None,
    )
    before_storage = footprint(original.root)
    original_inputs = input_hashes(original)
    evidence = {}
    court_sides = {}
    manifest = None
    store_audit = None
    with ExitStack() as stack:
        if args.apply:
            stack.enter_context(match_lock(original))
            if previous is not None and (file_sha(original.manifest_json) != previous.manifest_sha256
                                         or file_sha(original.checksums) != previous.checksums_sha256):
                raise ValueError("The match pin changed while preparing relocation")
        temporary = Path(stack.enter_context(TemporaryDirectory(
            prefix=".scene-relocation-", dir=original.root.parent if args.apply else output.parent,
        )))
        layout = MatchLayout(temporary / original.match_id) if args.apply else original
        if args.apply:
            stage_inputs(original, layout)
        shared_dir = layout.shared_scene_dir if args.apply else temporary / "shared"
        shared = shared_court(layout, args, shared_dir, copies)
        links, scores = sidecars(args, layout, shared_dir, copies)
        for name, row in clips.items():
            clip_store = layout.clip_scene_dir(name) if args.apply else temporary / name
            worker = ClipConversion(layout, row, sources, clip_store, copies, shared)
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
            proof = {
                "active_components": len(index["artifacts"]), "stored_descriptors": len(worker.by_path),
                "input_pins": worker.input_proof,
            }
            if previous is not None:
                current_path = original.clip_scene_dir(name) / "scene.json"
                current_index = previous.read_json(current_path)
                current = current_index["artifacts"]
                proof["changed_active_components"] = {
                    key: {"before": current.get(key), "after": new}
                    for key, new in index["artifacts"].items() if current.get(key) != new
                }
            evidence[clip_id] = proof
            if copies.preview and previous is None:
                continue
            settings = {
                "source_manifest_sha256": args.manifest_sha256,
                "components": {key: desc["identity"].get("settings", {}) for key, desc in sorted(worker.descriptors.items())},
            }
            config_bytes = pipeline_config_bytes(settings, ("match",))
            config_path = Path("configs") / f"{sha256(config_bytes).hexdigest()}.yaml"
            copies.bytes(worker.work / config_path, config_bytes)
            export_id = document_digest({"event_detection": worker.nodes["event_detection"], "player_identities": links.links_sha256})
            destination = worker.work / "exports" / export_id / "scene.npz"
            if previous is None:
                arrays = copy_export(archive, destination, scene_ids, scene_rows, scores[clip_id], worker.clip["num_frames"])
                archive_sha = file_sha(destination)
            else:
                prior = current_index["exports"]["scene"]["files"]["scene"]
                existing_archive = current_path.parent / prior["path"]
                if previous.reference(existing_archive)["sha256"] != prior["sha256"]:
                    raise ValueError(f"{clip_id}: selected archive differs from the existing match manifest")
                archive_sha = prior["sha256"]
                copies.put(existing_archive, destination, archive_sha)
                arrays = {} if copies.preview else compare_export_members(archive, destination)
            sidecar = destination.with_suffix(".metadata.json")
            metadata_sha = copies.json(sidecar, {**metadata, "player_identities": scene_ids})
            index["exports"] = {"scene": {
                "inputs": {"event_detection": worker.nodes["event_detection"]},
                "files": {
                    "scene": {"path": destination.relative_to(worker.work).as_posix(), "sha256": archive_sha},
                    "metadata": {"path": sidecar.relative_to(worker.work).as_posix(), "sha256": metadata_sha},
                },
            }}
            copies.json(worker.work / "scene.json", index)
            if copies.preview:
                prior_marker = previous.read_json(current_path.parent / "annotation.json")
                scene_version = prior_marker["scene_schema_version"]
                scene_arrays = prior_marker["arrays"]
            else:
                result = load_scene_result(worker.work)
                links.validate_scene(clip_id, result)
                scene_version = result.schema_version
                scene_arrays = scene_array_manifest(result)
            marker = {
                "version": 1, "clip_id": clip_id, "generator": "src.tennis_scene",
                "scene_index": "scene.json", "scene_result": destination.relative_to(worker.work).as_posix(),
                "pipeline_config": config_path.as_posix(), "scene_schema_version": scene_version,
                "clip_manifest_sha256": file_sha(layout.clip_json(name)),
                "media_sha256": {video["camera_id"]: video["sha256"] for video in worker.source["videos"]},
                "arrays": scene_arrays, "result_status": metadata["status"],
                "validity_statistics": metadata["validity_statistics"],
                "publication_identity_sha256": document_digest(json.loads(config_bytes)),
                "player_identity_links_sha256": links.links_sha256,
            }
            copies.json(worker.work / "annotation.json", marker)
            if not copies.preview:
                proof.update(arrays=arrays, identity_rows=len(scene_rows))
                print(f"Verified {clip_id}", flush=True)
        copies.json(shared_dir / "court_side.json", {
            "schema": "tennis_scene.match_court_side", "schema_version": 1, "clips": court_sides,
        })
        if existing:
            copies.charge("match_inventory_upper_bound", INVENTORY_WRITE_ALLOWANCE, 2)
        if args.apply:
            manifest = generate_match_manifest(layout.root)
            if existing:
                inventory_bytes = layout.manifest_json.stat().st_size + layout.checksums.stat().st_size
                if inventory_bytes > INVENTORY_WRITE_ALLOWANCE:
                    raise ValueError("Match inventory exceeds its write allowance")
                copies.new_files["match_inventory"] = copies.new_files.pop("match_inventory_upper_bound")
                copies.new_bytes.pop("match_inventory_upper_bound")
                copies.new_bytes["match_inventory"] = inventory_bytes
            if input_hashes(layout) != original_inputs or input_hashes(original) != original_inputs:
                raise ValueError("AI, human or evaluation inputs changed during migration")
            store_audit = audit(layout.root)
            with match_lock(layout):
                renameat2(layout.root, original.root, flags=RENAME_EXCHANGE)
                sync_directory(original.root.parent)
    after_storage = footprint(original.root) if args.apply else None
    added = {"files": dict(copies.new_files), "bytes": dict(copies.new_bytes)}
    write_evidence(output, {
        "clips": evidence, "copies": dict(copies.counts), "applied": args.apply, "manifest": manifest,
        "store_audit": store_audit,
        "writes": added, "storage_before": before_storage, "storage_after": after_storage,
        "input_hashes": original_inputs,
    })
    print(json.dumps({"clips": len(evidence), "copies": copies.counts, "applied": args.apply, "writes": added,
                      "storage_before": before_storage, "storage_after": after_storage}))


if __name__ == "__main__":
    run(parse_args())
