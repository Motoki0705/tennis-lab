"""Publish the edit-only JPEGs for one frozen B00 appearance condition."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.synthetic_data_generation.dataset.court.sample_store import open_court_store
from src.synthetic_data_generation.dataset.court.scale.core import (
    canonical_bytes,
    digest,
)
from src.synthetic_data_generation.dataset.court.scale.publication import (
    contained,
    read_json,
)
from src.tasks.court_detection.configuration import (
    SyntheticCourtDatasetSubsetSourceConfig,
)
from src.tasks.court_detection.data.inputs.appearance_variant import (
    APPEARANCE_VARIANT_SCHEMA,
    read_appearance_variant,
)
from src.tasks.court_detection.data.inputs.synthetic_court_dataset_subset import (
    SyntheticCourtDatasetSubsetInput,
)
from src.utils.data.image_record_store import ImageRecordStore, file_sha256


def baseline_jpegs(
    a0: SyntheticCourtDatasetSubsetInput,
    rows: list[dict[str, Any]],
) -> dict[str, bytes]:
    stores: dict[str, ImageRecordStore] = {}
    edited = {}
    for record, row in zip(a0.records("train"), rows, strict=True):
        pin = row["a0_jpeg"]
        source_record = record.payload["manifest_record"]
        if (
            record.sample_id != row["sample_id"]
            or digest({k: v for k, v in source_record.items() if k != "image_index"})
            != row["sparse_row_sha256"]
        ):
            raise ValueError(f"A0 order or sparse geometry changed: {record.sample_id}")
        if pin["store"] not in stores:
            stores[pin["store"]] = open_court_store(
                contained(a0.config.manifest.parent, pin["store"], directory=True)
            )
        jpeg = stores[pin["store"]].jpeg(pin["row"])
        if hashlib.sha256(jpeg).hexdigest() != pin["sha256"]:
            raise ValueError(f"A0 JPEG changed: {record.sample_id}")
        if row["edit"] is not None:
            edited[record.sample_id] = jpeg
    if len(edited) != 1024:
        raise ValueError("The edit inventory must contain the frozen 1,024 IDs.")
    return edited


def write_variant(
    root: Path,
    jpegs: dict[str, bytes],
    train_sha: str,
) -> Path:
    (root / "jpeg").mkdir(parents=True)
    records = []
    for sample_id, jpeg in jpegs.items():
        base_id = sample_id.split(":", 1)[1]
        relative = f"jpeg/{base_id}.jpg"
        (root / relative).write_bytes(jpeg)
        records.append(
            {
                "sample_id": sample_id,
                "path": relative,
                "sha256": hashlib.sha256(jpeg).hexdigest(),
            }
        )
    path = root / "variant.json"
    path.write_bytes(
        canonical_bytes(
            {
                "schema": APPEARANCE_VARIANT_SCHEMA,
                "train_subset_sha256": train_sha,
                "replacements": records,
            }
        )
    )
    return path


def verify_identity(
    a0: SyntheticCourtDatasetSubsetInput,
    rows: list[dict[str, Any]],
    train_sha: str,
) -> dict[str, int]:
    jpegs = baseline_jpegs(a0, rows)
    with TemporaryDirectory(dir=a0.config.manifest.parent) as temporary:
        manifest = write_variant(Path(temporary), jpegs, train_sha)
        _, replacements = read_appearance_variant(
            manifest, train_subset_sha256=train_sha, train_records=a0.records("train")
        )
        changed = [
            sample_id
            for sample_id, original in jpegs.items()
            if replacements[sample_id].path.read_bytes() != original
        ]
        if changed or replacements.keys() != jpegs.keys():
            raise ValueError(
                f"Round-tripped appearance bytes or IDs changed: {changed}"
            )
    return {
        "replacement_ids_checked": len(jpegs),
        "a0_identical_images": len(rows),
        "identical_sparse_rows": len(rows),
    }


def publish(
    inputs: Path,
    expected_sha: str,
    condition: str,
    edited_jpegs: Path,
    provenance_path: Path,
    *,
    no_edit_qa: Path | None = None,
) -> Path:
    manifest_path = inputs / "view-manifest.json"
    if file_sha256(manifest_path) != expected_sha:
        raise ValueError("View manifest hash changed.")
    manifest = read_json(manifest_path)
    if manifest["schema"] != "court_weather_sun_view_manifest_v1":
        raise ValueError("Expected the frozen B00 view manifest schema.")
    qa_payload = None
    if no_edit_qa is not None:
        from readiness import QA_NAME, QA_SHA_FIELD, check_geometry_qa

        qa_payload = no_edit_qa.read_bytes()
        check_geometry_qa(
            json.loads(qa_payload), manifest["samples"]["calibration"], expected_sha
        )
    provenance = read_json(provenance_path)
    if (
        set(provenance)
        != {
            "generator_commit",
            "dependencies",
            "weights",
            "settings",
            "failed_sample_ids",
        }
        or any(
            provenance[field] is None
            for field in ("generator_commit", "dependencies", "weights", "settings")
        )
        or provenance["failed_sample_ids"] != []
    ):
        raise ValueError(
            "A condition requires complete provenance and an empty failed ID list."
        )
    selections = manifest["selection_files"]
    train = contained(inputs, selections["train"]["path"])
    val = contained(inputs, selections["fit_val"]["path"])
    train_sha = selections["train"]["sha256"]
    if (
        file_sha256(train) != train_sha
        or file_sha256(val) != selections["fit_val"]["sha256"]
    ):
        raise ValueError("Frozen A0 subset hash changed.")
    output = train.parent / "appearance" / condition
    if output.exists():
        raise FileExistsError(output)
    a0 = SyntheticCourtDatasetSubsetInput(
        SyntheticCourtDatasetSubsetSourceConfig(
            "synthetic_court_dataset_subset",
            "v3",
            "target_court",
            train,
            val,
            appearance_manifest=None,
        )
    )
    rows = manifest["samples"]["train"]
    original = baseline_jpegs(a0, rows)
    expected = {f"{key.split(':', 1)[1]}.jpg": key for key in original}
    supplied = {item.name: item for item in edited_jpegs.iterdir()}
    if supplied.keys() != expected.keys():
        raise ValueError(
            f"Missing edit files: {sorted(expected.keys() - supplied.keys())}; "
            f"unexpected files: {sorted(supplied.keys() - expected.keys())}"
        )
    rendered = {key: supplied[name].read_bytes() for name, key in expected.items()}
    equal = [key for key, jpeg in rendered.items() if jpeg == original[key]]
    if equal:
        raise ValueError(f"Edited JPEGs equal the original bytes: {equal}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".variant-") as temporary:
        stage = Path(temporary) / "condition"
        appearance_path = write_variant(stage, rendered, train_sha)
        appearance_sha, replacements = read_appearance_variant(
            appearance_path,
            train_subset_sha256=train_sha,
            train_records=a0.records("train"),
        )
        if replacements.keys() != original.keys():
            raise ValueError("Published replacements do not match the frozen edit IDs.")
        qa_pin = {}
        if qa_payload is not None:
            (stage / QA_NAME).write_bytes(qa_payload)
            qa_pin[QA_SHA_FIELD] = hashlib.sha256(qa_payload).hexdigest()
        (stage / "publication.json").write_bytes(
            canonical_bytes(
                {
                    "condition": condition,
                    "view_manifest_sha256": expected_sha,
                    "variant_sha256": appearance_sha,
                    "ordered_ids_sha256": digest([row["sample_id"] for row in rows]),
                    "ordered_sparse_rows_sha256": digest(
                        [row["sparse_row_sha256"] for row in rows]
                    ),
                    "ordered_jpeg_sha256": digest(
                        [
                            replacements[row["sample_id"]].sha256
                            if row["sample_id"] in replacements
                            else row["a0_jpeg"]["sha256"]
                            for row in rows
                        ]
                    ),
                    "images": len(rows),
                    "edits": len(replacements),
                    "unchanged_images": len(rows) - len(replacements),
                    "provenance": provenance,
                    **qa_pin,
                }
            )
        )
        stage.rename(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--view-manifest-sha256", required=True)
    parser.add_argument("--condition", choices=("W1", "W2", "S1", "S2"), required=True)
    parser.add_argument("--edited-jpegs", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--no-edit-qa", type=Path)
    args = parser.parse_args()
    print(
        publish(
            args.inputs,
            args.view_manifest_sha256,
            args.condition,
            args.edited_jpegs,
            args.provenance,
            no_edit_qa=args.no_edit_qa,
        )
    )


if __name__ == "__main__":
    main()
