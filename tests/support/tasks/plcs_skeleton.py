import numpy as np

from tests.support.geometry.skeleton import coco_pose_m


def _archive_arrays() -> tuple[np.ndarray, np.ndarray]:
    pose = coco_pose_m().numpy()
    return np.stack([pose, np.zeros_like(pose), np.full_like(pose, np.nan)]), np.array(
        [False, False, True]
    )
