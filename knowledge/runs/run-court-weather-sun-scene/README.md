# B00 scene and lighting inputs

These CPU tools prepare the public NHT scene and the frozen camera and sun assignments for [#2710](https://github.com/Motoki0705/tennis-lab/issues/2710). Use the view manifest pinned by [the foundation run](../run-court-weather-sun-foundation/README.md). The output uses the original NHT world frame and image raster.

## Verification design

| Contract | Check |
|---|---|
| COLMAP intrinsics and pose preserve the source pixels and camera z-depth | Use a small CPU fixture with unequal focal lengths, an off-center principal point, and a camera transformed by a rotated and translated similarity. Read the emitted quaternion and coordinates and compare with an independent pinhole calculation. Change the raster without updating K to exercise validation. The real CLI also checks all sparse points against each of the 491 cameras and records the maximum reprojection and depth errors. |
| Synthetic export preserves the frozen order, dimensions, and NHT poses | Compare frozen transforms with the metric scene adapter. Exercise inconsistent geometry and retain only the explicitly requested rendering cohorts. |
| The sun, sky, EXR, and display transform agree on the physical inputs | Compare the disk area and its first moment, the sky's up-facing irradiance, cardinal directions under rotation, and the length and sign of a post's shadow against analytical values. Decode an EXR on CPU and check its axis convention and HDR values. Check known display values at exposure 1 and a changed exposure, then verify the repository JPEG encoding. |
| Existing geometry and data contracts | Reuse the scene projection, metric adapter, shard reuse, and ordered subset tests listed in the final evidence. |

The fixture tests target a few seconds per case and require no scene assets. The real B00 run measures the complete camera and point inventory separately.

## Run the preparation

Set `INPUTS` to the foundation's frozen inputs directory, `B00_SCENE` to the original B00 scene on the managed mirror, and `CAMPAIGN` to this worktree's campaign output directory. Use the foundation's pinned view manifest SHA-256.

```bash
export PYTHONPATH=.
VIEW_SHA=a253af5aff4927cc5dabdca095149e8bf7662e4d3136222637333ac89504494b
env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python knowledge/runs/run-court-weather-sun-scene/prepare_scene.py \
  --view-manifest "$INPUTS/view-manifest.json" --view-manifest-sha256 "$VIEW_SHA" \
  --scene-root "$B00_SCENE" --output "$CAMPAIGN/scene"
env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python knowledge/runs/run-court-weather-sun-scene/lighting.py \
  --view-manifest "$INPUTS/view-manifest.json" --view-manifest-sha256 "$VIEW_SHA" \
  --scene-root "$B00_SCENE" --output "$CAMPAIGN/lighting" \
  --sun-samples 16 --exposure 1 --exr-cell a000-e45-i100
```

Both commands publish a new directory after validation and print the receipt path and SHA-256. The receipts record the frozen inputs and hash every file they publish.

- `scene/images/` contains copies of the pinned, undistorted 959×539 PNGs. `scene/sparse/0/` holds the COLMAP text model and a binary little-endian `points3D.ply`. The point seeds come from the normalized NHT export. Both COLMAP observation fields are empty because the exported point cloud carries positions and colors. `scene/captured-splits.json` gives the capture IDs, image names, COLMAP image IDs, and exact train/validation split. [COLMAP text model format](https://colmap.github.io/format.html#text-format)
- `scene/cameras/{train,calibration,stress}.json` preserves the frozen row order, dimensions, and K. Each row supplies `R_w2c`, `t_w2c`, and `base_sample_id`. COLMAP and the JSON cameras share the OpenCV camera axes and the original normalized NHT world frame. The foundation supplies fit validation through its A0 subset.
- `lighting/lights/` has one recipe for each of the 36 frozen cells. Join a camera's `base_sample_id` to the receipt's per-split `assignments`. Each recipe carries the 0.53° disk direction and quadrature directions in the court and NHT frames, weights in steradians, normal-incidence irradiance, and the fixed D65 sky and display parameters. The disk sample count accepts 8, 16, or 32.
- Use `--exr-cell` once per debugging map to export float32 scene-linear RGB with FFmpeg. The map uses the `court-000` axes and pixel centers. At the equator, +X is the map center, +Y is three quarters across, and the top is +Z. The sky is averaged in solid angle and the solar disk coverage is supersampled. The quadrature in each recipe provides the direct light for renderer integration.
- `lighting.linear_to_rgb8` and `lighting.encode_linear_jpeg` accept finite nonnegative scene-linear RGB and positive exposure. The transform applies luminance Reinhard followed by one sRGB OETF. The JPEG helper uses the repository's quality-95 encoder.

## B00 verification

The outputs are under `outputs/court_detection/campaign/weather-sun-ablation-v1/` in the sun worktree. The camera export preserved the 429/62 capture split, all 217,407 sparse points, and the ordered 2,048/32/32 synthetic views. It checked 106,746,837 camera/point pairs. The 43,149,162 in-frame pairs had a maximum pixel displacement of `7.142612517758017e-11` px. The maximum camera-z error over all pairs was `4.263256414560601e-14` NHT units. The lighting receipt preserved 1,024/32/32 edited IDs and their original sun parameters. FFprobe read the exported map as 8192×4096 RGB float32. All 499 scene output hashes and 37 lighting output hashes matched their receipts.

| File | SHA-256 |
|---|---|
| `scene/scene-manifest.json` | `a81e98d6c2284fea3ef1e8e720a2f521f1f6bf12c2389a3f27de26745bee8816` |
| `scene/sparse/0/cameras.txt` | `eb8fa514a11c435a820c836d744b6d321127111ae95db18d65a5414b006e7bd5` |
| `scene/sparse/0/images.txt` | `68ba7335a56d7f77dabbcfad405d134942c4ae4422183febb35dd0e672909c63` |
| `scene/sparse/0/points3D.txt` | `0f9fec041cf459baa958c04778a820ca8ff21f98c743e76285b16fc0b73d1ac0` |
| `scene/sparse/0/points3D.ply` | `0a2ea7bf0615ce989a64a0ed0364ea524681956d7081e85b0e962a189b04d037` |
| `scene/cameras/train.json` | `338cd23e079d16530e906fa48a1956facfe64ba06aa681824e830b99b721ac94` |
| `lighting/lighting-manifest.json` | `b32df9b9cc5e6511bea9a44f649d5e3d56880f884ce92cb18c4be6b21806f96d` |
| `lighting/exr/a000-e45-i100.exr` | `1fa3245c9c89d3406f6c0a725e03524dbaeebea5c3e974fe8c1add4707312980` |

```bash
export PYTHONPATH=knowledge/runs/run-court-weather-sun-scene:.
env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -n 0 -q --no-cov --durations=0 \
  knowledge/runs/run-court-weather-sun-scene \
  tests/unit/synthetic_data_generation/test_scene_contract.py::test_scene_camera_strict_json_round_trip_and_projection \
  tests/unit/synthetic_data_generation/alignment/test_contracts.py::test_metric_scene_adapter_keeps_nht_similarity_outside_rigid_court_contracts \
  tests/unit/synthetic_data_generation/dataset/court/test_shards.py::test_shard_reuse_is_attempt_local_and_semantically_validated \
  tests/integration/tasks/court_detection/test_dataset_subset.py::test_subset_preserves_order_and_supervision
```
