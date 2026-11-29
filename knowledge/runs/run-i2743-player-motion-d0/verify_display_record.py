"""Verify that the committed display evidence refers to the measured CPU outputs."""

import argparse
import subprocess
from pathlib import Path

from inputs import check_hash, read_json, sha256

RUN = Path(__file__).parent


def verify(diagnosis: Path, output: Path) -> None:
    evidence = read_json(RUN / "display-execution.json")
    for name, digest in evidence["executed_script_sha256"].items():
        check_hash(RUN / name, digest)
    audit_path = RUN / "display-audit.json"
    examples_path = RUN / "display-examples.json"
    check_hash(output / "audit.json", sha256(audit_path))
    check_hash(output / "frames/examples.json", sha256(examples_path))
    audit = read_json(audit_path)
    check_hash(RUN / "evaluation-manifest.json", audit["evaluation_manifest_sha256"])
    check_hash(diagnosis / "episodes.json", audit["episodes_sha256"])
    for name, digest in audit["source_sha256"].items():
        check_hash(Path(name), digest)
    subprocess.run(
        ["git", "diff", "--quiet", evidence["pipeline_head"], "HEAD", "--", "src"],
        check=True,
    )
    examples = read_json(examples_path)
    for image in examples["figures"]:
        check_hash(output / "frames" / image["file"], image["sha256"])
    for key, mode in (("blender_default", "default"), ("blender_no_fill", "no-fill")):
        record = examples["checks"][key]
        check_hash(
            output / "blender" / mode / "manifest.json", record["manifest_sha256"]
        )
        for name, digest in record["pc2_sha256"].items():
            check_hash(output / "blender" / mode / name, digest)
    check_hash(
        output / "frames/player-view/manifest.json",
        examples["checks"]["player_view"]["manifest_sha256"],
    )
    print(
        f"{len(audit['clips'])} validation clips, {audit['wrap_events_with_mesh_endpoints']} wraps, "
        f"{audit['physical_events_with_mesh_endpoints']} physical jump candidates, "
        f"{audit['blender_default_filled_episodes']} Blender fills and {len(examples['figures'])} figures verified."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnosis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.diagnosis, args.output)
