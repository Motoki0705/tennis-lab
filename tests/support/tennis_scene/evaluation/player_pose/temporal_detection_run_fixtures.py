import numpy as np

from tests.support.tennis_scene.temporal_detection import run as run


def _step(run, frame, last, track_id, origin=0):
    contract = run.sequence_contract
    boxes = np.array([[2, 0, 4, 2], [0, 0, 2, 2]], dtype=np.float32)
    return contract.StepOutput(
        frame,
        last,
        contract.RawRows(
            boxes,
            np.array([0.875, 0.50], dtype=np.float32),
            np.array([0, 1], dtype=np.uint8),
        ),
        contract.TrackRows(
            boxes[1:],
            np.array([0.50], dtype=np.float32),
            np.array([track_id], dtype=np.int64),
            np.array([origin], dtype=np.uint8),
            np.array([1 if origin == 0 else -1], dtype=np.int64),
        ),
    )


def _pixels(series, indices):
    width, height = series.size_wh
    for index in indices:
        yield index, np.full((height, width, 3), index % 256, dtype=np.uint8)
