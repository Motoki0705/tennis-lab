from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from src.tasks.player_association.review.service import AssociationReviewService
from src.tennis_scene.pipeline.components.people.person_tracking import (
    PersonTrackingModule,
)
from src.utils.checksum import dual_sha256
from tests.unit.tasks.player_association.review.conftest import (
    review_inputs as review_inputs,
)
from tests.unit.tasks.player_association.review.conftest import service as service


def set_track_version(store: Path, version: int) -> None:
    index_path = store / "scene.json"
    index = json.loads(index_path.read_text())
    for node in ("person_tracking/cam0", "person_tracking/cam1"):
        reference = index["artifacts"][node]
        path = store / reference["path"]
        descriptor = json.loads(path.read_text())
        descriptor["output_version"] = reference["version"] = version
        path.write_text(json.dumps(descriptor))
        reference["sha256"] = dual_sha256(path)
    index_path.write_text(json.dumps(index))


def test_saved_pairs_use_candidate_mapping_and_exact_observation_run(
    service: AssociationReviewService,
) -> None:
    scores = service.frame(
        "match_001/clip_000", 0, report_id=0, camera="cam0", track_id=7
    )["scores"]
    assert scores["available"]
    pair = scores["pairs"][0]
    assert (pair["from"]["track_id"], pair["to"]["track_id"]) == (7, 12)
    assert pair["geometry"] == 1.2
    assert "appearance" not in pair
    assert "historical" in scores["method"]


def test_observations_of_the_current_pipeline_are_read(
    review_inputs: dict[str, Any],
) -> None:
    version = PersonTrackingModule.io.version
    set_track_version(review_inputs["store"], version)
    service = AssociationReviewService(
        review_inputs["dataset"], review_inputs["artifacts"]
    )
    provenance = service.detail(review_inputs["clip_id"])["provenance"]
    assert provenance["track_versions"] == {"cam0": version, "cam1": version}


def test_v5_raw_reference_uses_saved_receipts_and_excludes_gsi(
    review_inputs: dict[str, Any],
) -> None:
    run, clip_id = review_inputs["run"], review_inputs["clip_id"]
    (run / "observe.json").unlink()
    target = run / clip_id
    target.mkdir(parents=True)
    store = target / "store"
    shutil.move(str(review_inputs["store"]), store)
    set_track_version(store, 5)
    receipt = target / "person-execute.json"
    receipt.write_text("{}")
    labels = json.loads(review_inputs["label"].read_text())
    labels["provenance"]["raw_receipt"] = {
        "path": str(receipt),
        "sha256": dual_sha256(receipt),
    }
    review_inputs["label"].write_text(json.dumps(labels))
    court = {
        c: {
            "status": "ok",
            "calibration": {
                "views": [
                    {
                        "camera": {
                            "camera_id": c,
                            "intrinsic": [[100, 0, 80], [0, 100, 48], [0, 0, 1]],
                            "rotation": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
                            "translation": [0, 0, 10],
                        }
                    }
                ]
            },
        }
        for c in ("cam0", "cam1")
    }
    (target / "court-execute.json").write_text(json.dumps(court))
    (target / "prediction.json").write_text(
        json.dumps({"clip": clip_id, "view_half_turns": [False, True]})
    )
    service = AssociationReviewService(
        review_inputs["dataset"], review_inputs["artifacts"]
    )
    detail = service.detail(clip_id)
    assert detail["provenance"]["layout"] == "raw_reference_v5"
    assert detail["provenance"]["track_versions"] == {"cam0": 5, "cam1": 5}
    assert not any(
        o["camera"] == "cam0" for o in service.frame(clip_id, 2)["observations"]
    )
    players = [
        o
        for o in service.frame(clip_id, 0)["observations"]
        if o["label_state"] == "player"
    ]
    assert np.allclose(players[0]["footpoint"], -np.array(players[1]["footpoint"]))
