"""The script of the page reads the packed points, and projects them as the scoring."""

from __future__ import annotations

import json
import subprocess

import numpy as np

from src.tasks.mono_scene_fm.selfcorrect.steps_page.build import HERE
from src.tasks.mono_scene_fm.selfcorrect.steps_page.pack import pack
from src.utils.geometry.triangulation import PinholeCamera
from tests.support.tasks.mono_scene_fm.selfcorrect import CENTRE, K, R

READ = """
const { centreOf, projector, unpack } = await import(process.argv[1]);
const { packed, camera } = JSON.parse(await new Response(process.stdin).text());
const { steps, frames, points, get } = unpack(packed);
const project = projector(camera), found = [];
for (let s = 0; s < steps; s++) for (let f = 0; f < frames; f++)
  for (let p = 0; p < points; p++) found.push([...get(s, f, p), ...project(...get(s, f, p))]);
console.log(JSON.stringify({ found, centre: centreOf(camera) }));
"""


def in_the_page(points, camera):
    given = dict(packed=pack(points), camera=camera)
    done = subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            READ,
            (HERE / "static/scene.js").as_uri(),
        ],
        input=json.dumps(given),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(done.stdout)


def test_points_come_back_to_half_a_millimetre_and_to_the_same_pixels():
    rng = np.random.default_rng(1)
    # Far apart and close together, on both sides of zero: numbers of one to four bytes.
    size = np.array([1e-3, 0.05, 3.0, 40.0])[:, None]
    points = (rng.normal(size=(5, 7, 4, 3)) * size).astype(np.float32)
    t = -R @ CENTRE
    found = in_the_page(points, dict(K=K.tolist(), R=R.tolist(), t=t.tolist()))
    np.testing.assert_allclose(found["centre"], CENTRE, atol=1e-9)
    values = np.array(found["found"], float).reshape(5, 7, 4, 6)
    assert np.abs(values[..., :3] - points).max() <= 0.5e-3 + 1e-6
    uv, front = PinholeCamera("cam0", K, R, t).project(values[..., :3])
    np.testing.assert_array_equal(values[..., 5].astype(bool), front)
    assert front.any() and not front.all()
    np.testing.assert_allclose(values[front, 3:5], uv[front], atol=1e-6)
