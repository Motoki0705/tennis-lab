"""Court inference preserves the validation geometry and its way back to the image."""
import numpy as np
import pytest
import torch
from PIL import Image

from src.tasks.court_detection.data.contracts import (
    CourtTargetBundleSpec,
    CourtTargetSpec,
)
from src.tasks.court_detection.model_io.contracts import CourtModelSpec
from src.tasks.court_detection.model_io.images import (
    CourtInputGeometry,
    court_input_geometry,
    prepare_court_input,
)


@pytest.mark.parametrize('height,width,expected', [(1080, 1920, (288, 512)), (1920, 1080, (512, 288)), (361, 848, (224, 512))])
def test_pose_input_has_long_side_512_and_only_minimum_patch_padding(height, width, expected):
    bundle = CourtTargetBundleSpec({'kp': CourtTargetSpec('kp', 'test', 1, ('point',), torch.float32, False)})
    spec = CourtModelSpec(bundle, 3, 512, pose_long_side=True, patch_size=16)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    prepared = prepare_court_input(image, spec=spec, device=torch.device('cpu'))
    assert prepared.images.shape == (1, 3, *expected)
    assert prepared.original_size_hw == (height, width)
    assert prepared.source_from_model.scale_xy == pytest.approx((max(height, width) / 512,) * 2)
    assert all(0 <= padded - content < 16 for padded, content in zip(expected, prepared.content_size_hw, strict=True))
    pil = prepare_court_input(Image.fromarray(image), spec=spec, device=torch.device('cpu'))
    torch.testing.assert_close(pil.images, prepared.images)


@pytest.mark.parametrize('pose_long_side,short_side', [(True, 512), (False, 288)])
def test_mapping_returns_what_the_model_sees_to_its_image_position(pose_long_side, short_side):
    """A blob is measured in the real model input, near two opposite corners.

    The two routes resample with different pixel conventions, and a mapping of the
    wrong one is off by up to 1.4 px here without any other symptom.
    """
    bundle = CourtTargetBundleSpec({'kp': CourtTargetSpec('kp', 'test', 1, ('point',), torch.float32, False)})
    spec = CourtModelSpec(bundle, 3, short_side, pose_long_side=pose_long_side, patch_size=16)
    y, x = np.mgrid[:1080, :1920]
    for centre in ((90.0, 70.0), (1830.0, 1010.0)):
        blob = np.exp(-((x - centre[0]) ** 2 + (y - centre[1]) ** 2) / (2 * 12.0 ** 2))
        image = np.repeat(np.rint(255 * blob).astype(np.uint8)[..., None], 3, axis=2)
        prepared = prepare_court_input(image, spec=spec, device=torch.device('cpu'))
        # Known without the image, for outputs that were stored on the native grid.
        assert court_input_geometry((1080, 1920), spec=spec) == CourtInputGeometry(
            tuple(prepared.images.shape[-2:]), prepared.source_from_model)
        seen = prepared.images[0, 0].numpy()
        seen = np.clip(seen - seen.min() - 0.02, 0, None)  # drop the black background
        rows, columns = np.mgrid[:seen.shape[0], :seen.shape[1]]
        model_xy = np.array([(seen * columns).sum(), (seen * rows).sum()]) / seen.sum()
        mapping = prepared.source_from_model
        np.testing.assert_allclose(model_xy * mapping.scale_xy + mapping.offset_xy, centre, atol=0.15)
