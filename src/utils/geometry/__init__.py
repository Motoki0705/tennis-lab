"""Shared geometry utilities.

Submodules:

- :mod:`affine` — image-space affine matrix builders and point transforms.
- :mod:`angles` — wrapped-angle / vector primitives (torch).
- :mod:`skeleton` — COCO-17 joint-angle, torsion, twist, bone-length (torch).
- :mod:`court_pose` — normalized-court <-> world/court pose conversions (torch).
- :mod:`matrices` — rotation matrices and rigid SMPL transforms (numpy).
- :mod:`rotation_conversions` — axis-angle / quaternion / matrix / 6D
  conversions (torch, PyTorch3D-compatible).
- :mod:`keypoints` — pixel <-> normalized keypoint conversions (numpy).
- :mod:`image_size` — image-dimension arithmetic (short-side resize) and the
  mapping from a resized image back to its source.

Import from the relevant submodule (e.g.
``from src.utils.geometry.angles import angular_error``). Nothing is loaded here, so that
programs without tensors do not wait for torch.
"""
