import json
from pathlib import Path

import numpy as np
import torch

from src.submodules.models import Pose2DFrameSequenceRequest, Pose2DResult
from src.tasks.person_tracking.archive import load_features, save_features
from src.tasks.person_tracking.features import FeatureExtractor
from tests.support.tasks.person_tracking.features_fixtures import Encoder


def test_meiji_cam1_frame76_preserves_real_heatmap_peak_and_prompt(tmp_path: Path) -> None:
    """CPU replay of the exact box/pose inputs that tripped run-2's <=1 check."""
    fixture = json.loads((Path(__file__).parent / 'fixtures/meiji_cam1_frame76.json').read_text())
    poses = np.asarray(fixture['poses'], np.float32)
    assert poses[0, 1, 2] == np.float32(1.0053298473358154)

    class RecordedPose:
        def predict(self, request: Pose2DFrameSequenceRequest) -> Pose2DResult:
            assert request.frame_indices.tolist() == [76, 76]
            np.testing.assert_array_equal(request.bbx_xys.numpy(), np.asarray(fixture['squares'], np.float32))
            return Pose2DResult(torch.from_numpy(poses.copy()))

    encoder = Encoder()
    result = FeatureExtractor(RecordedPose(), encoder).extract(
        76, np.zeros((1080, 1920, 3), np.uint8), np.asarray(fixture['rows'], np.int64),
        np.asarray(fixture['boxes'], np.float32), np.array([.989166677, .752447248], np.float32),
    )
    np.testing.assert_array_equal(result.poses, poses)
    np.testing.assert_array_equal(encoder.prompts[0][..., 2].numpy(), poses[..., 2])
    assert result.appearance_valid.all()
    # Archive timeline begins at zero; preserve rows and raw peaks on roundtrip.
    from dataclasses import replace
    path = tmp_path / 'features.npz'
    save_features(path, [replace(result, frame=0)], {'fixture_frame': 76})
    frames, _ = load_features(path)
    np.testing.assert_array_equal(frames[0].poses, poses)
