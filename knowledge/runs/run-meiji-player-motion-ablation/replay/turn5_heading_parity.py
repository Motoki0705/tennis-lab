"""Rebuild the frozen validation reference from the merged checkout."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from compare_validation import sha256
from turn2_validation import AUDIT, AUDIT_SHA, read
from turn3_eval import validation_metrics as parity

from src.tennis_scene.evaluation.body_placement import heading, stages
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import (
    source_commit,
    source_digests,
)
from src.tennis_scene.player_motion_refinement.v5_replay import (
    load_replay,
    read_manifest,
)
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "turn3-formal"
MAIN = "5d7932225e3406ab3aa8b82aedba604483d81c2b"
PR_HEAD = "9f68aced0761b03e53ffc9d80ad58de6f269c676"
PRIOR_ARRAY_LIST_SHA = (
    "f4da52c191526598af971376b01ebe6571bffe146e59dd634bf5fe88d7ceb54c"
)
FIELDS = ("heading_score_mask", "reference_heading_rad")
FILES = {
    "heading.py": parity.REFERENCE_MODULE_SHA,
    "stages.py": "b368a83c53986cd518a4c1795cb30ee1b27734ae3a4a23d5798cdf1bf44b6aaf",
    "README.md": parity.REFERENCE_README_SHA,
}


def reference_files(commit):
    relative = Path("src/tennis_scene/evaluation/body_placement")
    directory = PROJECT_ROOT / relative
    expected_modules = (directory / "heading.py", directory / "stages.py")
    imported = tuple(Path(module.__file__).resolve() for module in (heading, stages))
    if imported != expected_modules:
        raise ValueError("Reference modules were imported from a different checkout")
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", MAIN, commit],
        cwd=PROJECT_ROOT,
        check=True,
    )
    files = {}
    for name, expected in FILES.items():
        revisions = (parity.REFERENCE_HEAD, PR_HEAD, MAIN, commit)
        pins = {
            revision: parity.hash_bytes(
                subprocess.check_output(
                    ["git", "show", f"{revision}:{relative / name}"], cwd=PROJECT_ROOT
                )
            ).hexdigest()
            for revision in revisions
        }
        digest = sha256(directory / name)
        files[name] = {
            "current_sha256": digest,
            "git_revision_sha256": pins,
            "matches_turn3": digest == expected,
        }
        if pins[parity.REFERENCE_HEAD] != expected or pins[commit] != digest:
            raise ValueError(
                f"Reference source differs from its pinned git blob: {name}"
            )
    return files


def difference(previous, current, field, axes_match, new_row):
    """Describe row-level differences if two canonical hashes disagree."""
    if previous.shape != current.shape or not axes_match:
        return {
            "previous_shape": list(previous.shape),
            "current_shape": list(current.shape),
            "same_row_axes": axes_match,
            "changed_rows": None,
        }
    if field == "heading_score_mask":
        changed = previous != current
        extra = {
            "added": int((~previous & current).sum()),
            "removed": int((previous & ~current).sum()),
        }
    else:

        def bits(values):
            array = np.array(values, dtype="<f8", order="C", copy=True)
            as_int = array.view("<u8")
            as_int[np.isnan(array)] = 0x7FF8000000000000
            return as_int

        changed = bits(previous) != bits(current)
        jointly_finite = np.isfinite(previous) & np.isfinite(current) & changed
        delta = current[jointly_finite] - previous[jointly_finite]
        circular = (delta + np.pi) % (2 * np.pi) - np.pi
        extra = {
            "finite_status_changes": int(
                (np.isfinite(previous) != np.isfinite(current)).sum()
            ),
            "maximum_circular_difference_rad": float(np.max(np.abs(circular)))
            if circular.size
            else None,
        }
    examples = []
    for player, frame in np.argwhere(changed)[:12]:
        a, b = previous[player, frame], current[player, frame]
        examples.append(
            {
                "raw_player_id": new_row["raw_player_ids"][player],
                "frame": int(frame) + new_row["frames"][0],
                "previous": a.item() if np.isfinite(a) else None,
                "current": b.item() if np.isfinite(b) else None,
            }
        )
    return {"changed_rows": int(changed.sum()), "first_changes": examples, **extra}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("benchmark", "tracks", "trace", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    benchmark = args.benchmark.resolve()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        raise ValueError("Use a new output directory inside outputs/validation-2855")
    manifest = read_manifest(benchmark, ROOT / "evaluation-manifest.json")
    pinned = read(OLD / "heading-array-sha256.json", PRIOR_ARRAY_LIST_SHA)
    if pinned["definition"] != parity.ARRAY_HASH_DEFINITION:
        raise ValueError("Turn 3 used different canonical array bytes")
    old = {row["clip_id"]: row for row in pinned["clips"]}
    validation = manifest["splits"]["val"]
    if len(old) != 11 or set(old) != set(validation):
        raise ValueError("Prior hashes and frozen validation split differ")
    entries = [e for e in manifest["clips"] if e["clip_id"] in old]
    if [entry["clip_id"] for entry in entries] != validation or any(
        entry["split"] != "val" for entry in entries
    ):
        raise ValueError("Expected only validation metadata in the fixed order")
    audit = read(AUDIT, AUDIT_SHA)
    commit = source_commit()
    files = reference_files(commit)
    code = document_digest(source_digests(PROJECT_ROOT / "src"))
    rows, comparisons = [], []
    with TemporaryDirectory(prefix=".turn5-heading-", dir=ROOT) as tmp:
        stage = Path(tmp) / "verified"
        stage.mkdir()
        for entry in entries:
            tick = perf_counter()
            clip_id = entry["clip_id"]
            tag = Path(clip_id).name
            clip = load_replay(benchmark, entry, args.tracks, commit, code)
            columns, row = parity.heading_reference(
                clip,
                entry,
                args.trace / tag / "stages.npz",
                audit["trace_files"][clip_id],
                audit,
                heading,
            )
            del clip
            prior = old[clip_id]
            same_axes = all(
                row[key] == prior[key] for key in ("raw_player_ids", "frames")
            )
            checked = {}
            with np.load(OLD / f"{tag}.npz", allow_pickle=False) as archived:
                for field in FIELDS:
                    previous, current = archived[field], columns[field]
                    expected, observed = prior[field], row[field]
                    if parity.hash_array(previous, expected["dtype"]) != expected:
                        raise ValueError(
                            f"Archived Turn 3 binary disagrees for {clip_id}/{field}"
                        )
                    match = same_axes and observed == expected
                    checked[field] = {
                        "match": match,
                        "turn3": expected,
                        "merged": observed,
                        "difference": None
                        if match
                        else difference(previous, current, field, same_axes, row),
                    }
            comparisons.append(
                {
                    "clip_id": clip_id,
                    "same_row_axes": same_axes,
                    **checked,
                    "elapsed_s": perf_counter() - tick,
                }
            )
            rows.append(row)
            np.savez_compressed(
                stage / f"{tag}.npz", **{key: columns[key] for key in FIELDS}
            )
            print(
                f"{clip_id}: mask={checked[FIELDS[0]]['match']}, "
                f"heading={checked[FIELDS[1]]['match']}, "
                f"{comparisons[-1]['elapsed_s']:.2f} s",
                flush=True,
            )
        matches = sum(row[key]["match"] for row in comparisons for key in FIELDS)
        reference = {
            "pr": 2874,
            "main_merge_commit": MAIN,
            "merged_pr_head": PR_HEAD,
            "turn3_head": parity.REFERENCE_HEAD,
            "mask_contract_commit": parity.MASK_CONTRACT_HEAD,
            "face_rule": heading.FaceRule.NOSE_EARS.value,
            "scoring_mask": "heading_score_mask",
            "strong": "reference_heading_strong",
            "source_files": files,
        }
        arrays = stage / "heading-array-sha256.json"
        write_json_atomic(
            arrays,
            {
                "definition": parity.ARRAY_HASH_DEFINITION,
                "reference": reference,
                "clips": rows,
            },
        )
        write_json_atomic(
            stage / "parity.json",
            {
                "split": "val",
                "comparison_branch_head": commit,
                "code_sha256": code,
                "reference": reference,
                "script_sha256": sha256(Path(__file__)),
                "evaluation_manifest_sha256": sha256(ROOT / "evaluation-manifest.json"),
                "benchmark_manifest_sha256": sha256(benchmark / "manifest.json"),
                "stage_audit_sha256": AUDIT_SHA,
                "previous_arrays_manifest_sha256": PRIOR_ARRAY_LIST_SHA,
                "merged_arrays_manifest_sha256": sha256(arrays),
                "matched_arrays": matches,
                "total_arrays": 2 * len(comparisons),
                "score_mask_rows": sum(row["score_mask"] for row in rows),
                "clips": comparisons,
                "elapsed_s": perf_counter() - started,
            },
        )
        stage.rename(output)
    print(
        f"{matches} / {2 * len(comparisons)} arrays match in "
        f"{perf_counter() - started:.2f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
