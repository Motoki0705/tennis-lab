"""Check the exact recorded component, array and selected export bytes."""
from collections import Counter
from hashlib import file_digest
from pathlib import Path
import json

root = Path("outputs/scene-store-preflight")
old = Path("data/tennis_multiview/processed/meiji_4cam")
release = old / "benchmarks/multiview-v6"
match = Path("data/tennis_multiview/matches/match_001")
runs = Path("../../../.worktree-outputs")
observations = runs / "parent-2278-issue-2363-primary/i2363/i2363-all-v1/inputs/dataset/videos/video_000/clips"
candidates = runs / "parent-1739-issue-2444-primary/i2444"
found = json.loads((root / "found.json").read_bytes())
if json.loads((root / "missing.json").read_bytes()):
    raise ValueError("Source locations have unresolved references")
published = json.loads((release / "manifest.json").read_bytes())
errors = []
counts = Counter()
device_bytes = Counter()
verified = {}

def identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

def check(path, expected, name, group):
    try:
        before = identity(path)
        if before not in verified:
            with path.open("rb") as stream:
                actual = file_digest(stream, "sha256").hexdigest()
            if before != identity(path):
                raise ValueError("source changed during checksum verification")
            verified[before] = actual
            device_bytes["same_device" if before[0] == match.stat().st_dev else "other_device"] += before[2]
        if verified[before] != expected:
            raise ValueError("SHA-256 mismatch")
    except (OSError, ValueError) as error:
        errors.append({"file": name, "error": type(error).__name__, "group": group})
    else:
        counts[group] += 1

release_scenes = {
    row["clip_id"].split("/")[1]: (release / row["scene"]["path"]).parent
    for row in published["clips"]
}
for clip, source_scene in release_scenes.items():
    target_clip = match / "clips" / clip
    source = json.loads((source_scene / "scene.json").read_bytes())
    for ref in source["exports"]["scene"]["files"].values():
        check(source_scene / ref["path"], ref["sha256"], f"{clip}/{ref['path']}", "adopted_export")
    for video in source["source"]["videos"]:
        camera = video["camera_id"]
        rel = f"{clip}/media/{camera}.mp4"
        check(target_clip / "media" / f"{camera}.mp4", video["sha256"], rel, "match_clip_media")

for file, (store, expected) in found.items():
    clip, path = file.split("/", 1)
    if store == "release":
        parent = release_scenes[clip]
    elif store == "observations":
        parent = observations / clip / "annotations/tennis_scene"
    elif store == "dataset":
        parent = old / "dataset/videos/video_000/clips" / clip / "annotations/tennis_scene"
    elif store.startswith("candidates:"):
        parent = candidates / store.removeprefix("candidates:") / "video_000" / clip
    elif store.startswith("prior:"):
        parent = release.with_name(f"multiview-v{store.removeprefix('prior:')}") / "videos/video_000/clips" / clip / "scene"
    else:
        raise ValueError("Unexpected component source")
    descriptor = parent / path
    check(descriptor, expected, file, "component_descriptor")
    for name, array in json.loads(descriptor.read_bytes())["arrays"].items():
        check(descriptor.parent / name, array["sha256"], f"{clip}/{Path(path).parent}/{name}", "component_array")

result = {
    "verified": counts,
    "unique_files": len(verified),
    "io_bytes_by_destination_device": device_bytes,
    "errors": errors,
}
(root / "verified-bytes.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({**result, "errors": len(errors)}, sort_keys=True))
if errors:
    raise SystemExit(1)
