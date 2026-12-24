"""The page picks the same source frame for a time as the exporter does."""

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from src.tennis_scene.human_annotation.timeline import source_frame_index
from src.utils.paths import PROJECT_ROOT

CORE = Path(PROJECT_ROOT) / "src/tennis_scene/human_annotation/web/static/core.js"
FRAMES_AT = """
import {readFileSync} from 'node:fs';
const {frameAt} = await import(process.argv[1]);
const cases = JSON.parse(readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(cases.map(([time, source]) => frameAt(source, time))));
"""


def test_page_and_exporter_agree_on_every_frame(rng: np.random.Generator) -> None:
    cases: list[tuple[float, dict[str, Any]]] = []
    for fps in (10.0, 25.0, 30.0, 60.0, 30000 / 1001, 60000 / 1001):
        for offset in (0.0, -1.0, 128.709, 54.142750000000006):
            source = {"offset_sec": offset, "fps": fps, "frame_count": 5000}
            index = rng.integers(-3, 5003, 200)
            halves = index + 0.5  # the ties, as far as floats have them
            anywhere = rng.uniform(0, 5000, 200)
            edges = [-1, -0.51, -0.5, -0.49, 4999.49, 4999.5, 4999.51, 5000]
            for frame in np.concatenate([index, halves, anywhere, edges]):
                cases.append((float(frame / fps - offset), source))
    result = subprocess.run(
        ["node", "--input-type=module", "-e", FRAMES_AT, CORE.as_uri()],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    expected = [source_frame_index(time, **source) for time, source in cases]
    shown = json.loads(result.stdout)
    assert shown == expected
    assert 100 < expected.count(None) < 300
