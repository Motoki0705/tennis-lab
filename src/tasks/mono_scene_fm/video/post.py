"""CPU: the fixed post2 correction of every saved scene. Its rules do not change here."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
)
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from ..evaluation.postprocess import load_prediction
from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from ..postprocess import Post2
from .table import read_inputs


def correct(
    directory: Path, scenes: Path, output: Path, checkpoints: Path, ankles: Path
) -> Row:
    """``output`` repeats MODEL/seedN.npz of the stage ``generate``."""
    given = read_inputs(directory)
    record = json_object((scenes / "summary.json").read_bytes(), "generation")
    if record["inputs_sha256"] != file_sha256(directory / "inputs.npz"):
        raise ValueError("The scenes were generated from other inputs")
    camera = PinholeCamera("cam0", *(given.table[k] for k in "KRt"))
    post = Post2(checkpoints, ankles)
    ball = given.balls["a1024"].numpy()
    hashes: Row = {}
    with publish(output) as pending:
        for name, model in record["models"].items():
            (pending / name).mkdir()
            for file, digest in model["predictions"].items():
                path = FileRef(scenes / name / file, digest).verify()
                scene = load_prediction(path, record["frames"])
                refined, _ = post(scene, camera, given.pose, ball, given.player_slots)
                np.savez(pending / name / file, **refined.arrays())
                hashes[f"{name}/{file}"] = file_sha256(pending / name / file)
        result: Row = dict(
            scenes_sha256=file_sha256(scenes / "summary.json"), files=hashes
        )
        save_json(result, pending / "summary.json")
    return result
