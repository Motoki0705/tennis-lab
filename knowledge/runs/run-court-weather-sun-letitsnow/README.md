# B00 Let it Snow! weather generation

This run implements derived W2 for the noncommercial research ablation in
[#2710](https://github.com/Motoki0705/tennis-lab/issues/2710). The rain and fog
pipelines use the upstream MPM solver and moving neural dynamics with
CogVideoX-2B Video-SDS. The ground transform comes from the accepted court-000
alignment. The [scene export](https://github.com/Motoki0705/tennis-lab/pull/3193) and
[weather generation contract](../run-court-weather-sun-generation/README.md)
define the inputs and common output layers.

## Verification design

| Contract | Failure | Smallest check |
| --- | --- | --- |
| Court-000 origin and y-up axes map to the fixed NHT world, and full K survives letterboxing and raster sampling | Transposed rotation, doubled scale or half-pixel error | Run-local CPU checks of asymmetric points and known pixel centers. Reuse `test_metric_scene_boundary.py::test_captured_and_planned_cameras_round_trip_at_nht_boundary`. GPU static raster smoke checks pixel support and gradients. |
| Train capture split and exact edited IDs/teachers survive the filesystem boundary | A held-out capture or another sample's RGB is consumed | Small run-local manifest and hash fixtures. Reuse the common frozen view and shard tests. |
| Track IDs preserve correct previous positions and birth velocity, and collision IDs never enter the visible rain layer | Position matched by row and a newly emitted particle starts at origin | Vendor CPU tests with nonconsecutive IDs. Rain/foam suppression is checked on the collision tick. Paired MPM continuation smoke checks persisted state. |
| Recurrent physics losses and Video-SDS reach moving parameters for both effects | Invalid gradient, silent GradScaler skip, or missing optimizer schedule and RNG on resume | Small GPU clips, then both effects at 9 frames, 720×480 and representative late ticks. Check actual parameter change and the next update after resuming. |
| Weather RGB uses the same display-linear, depth-gated composition as W1 | Hidden rain behind a surface contributes or alpha gradients omit transmittance | Use the common `test_composite.py` nodes. GPU fixture has particles in front of and behind a planar proxy and compares opacity gradients to finite differences. |

CPU fixtures are small and target at most a few seconds per case. GPU tests use
exclusive queue reservations with a 15-minute timeout per smoke job.

## Sources and changes

| Source | Upstream revision | Fork branch and revision | License and changed files |
| --- | --- | --- | --- |
| Let it Snow! | `dd02634adf2f6d6a847c1861729f6f221876ec34` | [`tennis-lab-i2710`](https://github.com/Motoki0705/let-it-snow/tree/tennis-lab-i2710), [`0eb08d9de999a0d7bef2cbbf101e374949cee320`](https://github.com/Motoki0705/let-it-snow/commit/0eb08d9de999a0d7bef2cbbf101e374949cee320) | MIT at root. Inria noncommercial research and evaluation terms for the bundled rasterizer and `simple-knn`. Taichi Elements upstream MIT. The table below and [vendor.json](vendor.json) list the fork changes. |
| 2D Gaussian Splatting | `f3e3b9fa67bbd1c75e05167ff37391d8dab2a678` | [`tennis-lab-i2710`](https://github.com/Motoki0705/2d-gaussian-splatting/tree/tennis-lab-i2710), [`00d16ae5e9b2e25d8d71f0658cc53260bdda77c6`](https://github.com/Motoki0705/2d-gaussian-splatting/commit/00d16ae5e9b2e25d8d71f0658cc53260bdda77c6) | Inria noncommercial research and evaluation terms. `scene/cameras.py`, `scene/dataset_readers.py`, `utils/camera_utils.py` carry the COLMAP principal point into the renderer and TSDF camera projection. `render.py` and `utils/mesh_utils.py` fuse one RGB-D view at a time in bounded mesh-only mode to lower host memory. `.gitmodules` and the surfel gitlink pin the CUDA 13 build fix. `simple-knn` uses the upstream gitlink recorded in [vendor.json](vendor.json). |
| 2DGS surfel rasterizer | `e0ed0207b3e0669960cfad70852200a4a5847f61` | [`tennis-lab-i2710`](https://github.com/Motoki0705/diff-surfel-rasterization/tree/tennis-lab-i2710), [`72b0edd385d823f99b1733ec56eeda5ed763320e`](https://github.com/Motoki0705/diff-surfel-rasterization/commit/72b0edd385d823f99b1733ec56eeda5ed763320e) | Inria noncommercial research and evaluation terms. `cuda_rasterizer/rasterizer_impl.h` includes `<cstdint>` for the fixed-width types used during CUDA 13 compilation. |
| CogVideoX-2B | [`1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01`](https://huggingface.co/zai-org/CogVideoX-2b/tree/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01) | Z.ai model in the standard Hugging Face cache | Apache-2.0. The model and T5 weights stay frozen. The pinned safetensors total 12.83 GiB. |

| Let it Snow! files | Derived-W2 change and relation to the public implementation |
| --- | --- |
| `scene/dataset_readers.py`, `scene/cameras.py`, `utils/camera_utils.py`, `weather_camera.py` | Use full PINHOLE intrinsics. The new camera manifest carries NHT camera-to-world, native size, application rectangle, and clip bounds. The CUDA projection puts integer samples at pixel centers. The SDS raster preserves B00 aspect and principal point within a 720×480 padded clip. |
| `weather_io.py`, `configs/rain.json`, `effects/{rain_effect,fog_effect,moving_weather,__init__}.py`, `models/gaussian_matrices.py` | Validate nested `appearance` fields and normalize scalar scales to three components. Use the public `GaussianMatrices` network and regularizers for both effects. Join trajectories by ID, reset births to their first observed position with zero initial displacement and detach state between ticks, as in the public optimizer. Compact per-tick active rows avoid allocating recurrent state for all historically emitted particles. The rain prompt omits wetting. Retired IDs stay in the MPM ledger and receive zero visible opacity. The fixed path has no `gm_fallen` branch for either effect. Use `--bg_path ""`. Legacy raw fog is available as a diagnostic. |
| `simulate.py`, `weather_simulate.py` | Use the public MPM solver and emission defaults with seeded NumPy and Taichi, an explicit CUDA pool and per-tick mmap arrays for active and retired IDs. For the registered domain, derive the floor from court-000 in the tennis-lab adapter and set its grid height to `0.05`. Keep the official rain stopping rule and track IDs. Horizontal fog uses an inside-domain rule because a near-zero vertical displacement is normal for fog. Snapshot particle, plasticity and affine fields, solver time and emission RNG for resumption. |
| `optimize.py`, `weather_optimize.py`, `weather_state.py`, `guidance/{cogvideox_guidance,fixed_weather}.py` | Run 9 frames at 720×480 and 1,000 optimizer updates, Adam `1e-4` with cosine, guidance `100`, and timestep range `20..980` annealed to upper bound `740`. The absolute update counter fixes the schedule across segments. Save optimizer, scheduler, scaler, RNG and timestep. Use the public BF16 CogVideoX weights and FP16 autocast. Encode T5 on CPU once per prompt and cache the result. Component and sequential transformer offload are exclusive. An optional VAE checkpoint wrapper carries the temporal convolution caches explicitly during recomputation. The bounded raster backward replays each detached recurrent frame against the SDS RGB gradient and the same adaptive physics and appearance losses. |
| `submodules/diff-gaussian-rasterization/{rasterize_points.*,cuda_rasterizer/{auxiliary.h,forward.*,backward.*,rasterizer.h,rasterizer_impl.cu},diff_gaussian_rasterization/__init__.py}` | Opt-in center camera-Z clipping before the first TSDF proxy hit. The shader accumulates display-linear premultiplied particle RGB and exposes differentiable transmittance for the frozen NHT background. Legacy static rendering uses its five-element output tuple. The compatibility fix passes clip limits explicitly at CUDA call sites because the host compiler could not expand `CUDART_INF_F` in a default argument. The renderer treats a mesh miss as open in the proxy. Net holes and missing proxy geometry need real-view QA. |
| `render.py`, `weather_render.py` | Group arbitrary cameras by episode and tick. Roll out state once per tick in order, share it across cameras, and use the learned moving weights across authorized episode seeds with the same appearance prior. A completed SDS checkpoint is required for QA or publication. The inference process imports no CogVideoX. |

The method and fixed SDS settings follow the paper's motion prior and Video-SDS
sections. Dry-background composition, shared TSDF visibility, moving-only fog
and dropping the visually fallen particles are derived choices. The 0.004
solver step is in normalized MPM coordinates. The manifest's weather tick is
an index into the output, with no physical speed or rainfall claim. [Paper and supplement](https://arxiv.org/html/2504.05296v4#S8.SS1)

## Setup and run boundary

Use the two separate Python 3.11.17 environments. `build_vendor.sh` installs
from the committed hash locks with Torch `2.9.1+cu130` and torchvision `0.24.1+cu130`,
then builds the pinned CUDA wheels with `CUDA_HOME=/usr/local/cuda-13.0` and
`TORCH_CUDA_ARCH_LIST=12.0`. The build receipt records commits, compiler and
Torch versions, lock and wheel SHA-256, and `cuobjdump` native `sm_120` output.
CPU imports succeeded for both Torch `2.9.1+cu130` environments with
torchvision `0.24.1+cu130` and Open3D `0.18.0`, and for W2 with Diffusers
`0.30.3`, Transformers `4.46.3` and Taichi `1.7.4`. The initial downloads of
the large Torch and Open3D wheels timed out at 30 seconds. The retry used
`UV_HTTP_TIMEOUT=240` and `UV_CONCURRENT_DOWNLOADS=1`.
The worktree's `outputs/.../vendor/letitsnow` and `vendor/2dgs` may be links
from E: to managed ext4 working directories on D:. Place the source, venv,
wheel output and extension cache together on D:. The existing project `.venv`
provides the file-boundary adapter and NHT public client.

```bash
bash knowledge/runs/run-court-weather-sun-letitsnow/build_vendor.sh letitsnow
bash knowledge/runs/run-court-weather-sun-letitsnow/build_vendor.sh 2dgs
```

Download the fixed Hugging Face revision once using `snapshot_download` in the
standard cache. Subsequent jobs set `HF_HUB_OFFLINE=1`. Use `prepare_inputs.py`
with the frozen scene manifest, accepted alignment and agreed weather bounds.
It builds a COLMAP directory whose image entries match the 429 training
captures. The shared source manifest and 62 held-out captures stay read-only.
Mesh inputs for MPM and raycast must be in the same NHT world.

`prepare_sds_views.py` pairs the captured train cameras with dry NHT RGB
rendered through the public CLI and separate mesh raycasts of first-hit Z.
The padded region is excluded from the weather layer. It belongs to neither
a calibration nor a training camera from the frozen JPEG pool.

For generated JPEGs, `shard_adapter.py` reads the common W2 request or all 32
calibration rows. It verifies the selected weather and camera payload against
the frozen manifest, uses common `composite_weather` on the verified A0 RGB,
and passes the resulting JPEG set to the shared shard publisher. Its settings
JSON uses `court_fixed_weather_settings_v1` and holds `view_manifest_sha256`,
`proxy_mesh` as a file pin, `near`, `far`, `opacity_strength` keyed by effect
then weak/medium, and `episodes` keyed by frozen `clip_id`. Each episode holds
`effect`, `particle_seed` and a `tracks` directory pinned by its manifest hash.
The checkpoint inventory uses `court_fixed_weather_checkpoints_v1` and maps
`effects` to `config` and `checkpoint` file pins. A file pin has `path` and
`sha256`. A track is simulated with the assigned seed, using the same fixed
effect configuration as the trained checkpoint.

## Native build evidence

The successful builds used GCC 13.3.0 and CUDA 13.0.88. `cuobjdump --list-elf`
showed four native `sm_120` images in each rasterizer and two in each
`simple-knn` wheel. The committed lockfiles keep the resolved dependencies
and hashes from the builds and omit the generated host-specific command header.
The 2DGS wheels below were built at `8090c099d990b87ac2311d81fe0ad96e848513c2`.
Both extension gitlinks are identical at the TSDF streaming commit.

| Environment | Dependency lock and SHA-256 | Wheel SHA-256 |
| --- | --- | --- |
| Let it Snow! | [letitsnow.requirements.lock.txt](letitsnow.requirements.lock.txt) `d82d9bb3bb3f3f1136dd4f574cb8dea0544908c6da2c2931965ed8302a6cd4af` | `diff_gaussian_rasterization` `9fb5758aa88f2eed7d2a4a0cdf3e63b26604f797e1b619878fb17a8f273c488d`, `simple_knn` `e279b3584dd657635fe65465ebe1b6e726eda0b3b227d677382b8ccd8e94bd96` |
| 2DGS | [2dgs.requirements.lock.txt](2dgs.requirements.lock.txt) `6f9bf1595da4785cfc987018dee3a0ee0235effbe543fdea30f917dcc641a7ec` | `diff_surfel_rasterization` `849aa9761613274f7fc8705964630c2648c59c46dfdc930ed14121829c8a7faa`, `simple_knn` `5e20b5b1d0dc0eda6be16aa58cb18abbbf13fd3773b27811e116566f5391af58` |

## Smoke and cost ledger

CPU validation used 10 new cases, 4 existing composition cases and the
existing metric-scene camera boundary case. All 15 passed in 1.31 seconds.
All 15 passed again in 0.80 seconds when qualifying the B00 static results.
The slowest case in that run was the 0.18-second SDS checkpoint check. A separate Taichi
CPU run compared a continuous 16-tick rain trajectory with a split at tick 8.
It finished with 320 particles, identical IDs and a maximum position
difference of `3.28e-7` in scene units. The actual B00 staging check
verified 429 capture image hashes and emitted `images.txt` SHA-256
`53107dda7119fcd61c66831f5bbc730e7199243a8bc71a92c29b0df8042676cd`.
Bounds used for this staging check are provisional. The production region and
weather strength multipliers require the common weather calibration.

The fixed model cache was verified offline at 13,774,687,212 safetensor bytes.
The initial rain and fog GPU jobs stopped while locating `nvidia-smi`. The
second attempts reached Taichi 1.7.4 and failed to load unversioned `libcuda.so`
from the queue environment. On WSL, the guard finds `nvidia-smi` in the driver
installation, and the MPM launcher adds the same directory to the child's
loader search. A CPU loader probe reproduced the missing library and found it
with the scoped path. The third pair started the Taichi CUDA backend and hit
`Out of CUDA pre-allocated memory` in `allocate_from_reserved_memory` while
adding 81 stationary particles. The assertion refers to Taichi's 2 GiB pool.
The sampled GPU total was 2.49 GiB. Both jobs exited 134 before tick 0, so they
produced no track manifest. `W2_MPM_RESUME=1` retries the same input and seed.
Both retries completed all 16 ticks with a 4 GiB pool, now the fixture default.
`W2_MPM_DEVICE_MEMORY_GB` overrides the reservation.
[Taichi 1.7.4 driver loader](https://github.com/taichi-dev/taichi/blob/v1.7.4/taichi/rhi/cuda/cuda_driver.cpp#L108)

| GPU diagnostic | Result | Queue wall | Torch allocated / reserved MiB | NVML total sampled peak MiB | Peak process RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 3DGS native fixture, 4 Gaussians | Forward/backward passed. Red maximum at `(37, 16)`. Transmittance `0.700000`, opacity gradient `0.750000` against finite difference `0.750005`, occluded opacity gradient `0`. | 14.328 s | 1.058 / 2.000 | 435.008 | 905.309 |
| 2DGS native fixture, 4 Gaussians | Forward/backward passed. Red maximum at `(37, 16)`. | 4.694 s | 0.339 / 2.000 | 274.340 | 854.344 |
| Rain/fog MPM, initial pair | `nvidia-smi` lookup failed before launching Taichi. | 1.716 s combined | — | — | — |
| Rain/fog MPM, second pair | Taichi `libcuda.so` lookup failed before MPM integration. | 3.309 s combined | — | 274.340 for each | — |
| Rain MPM, 2 GiB pool | CUDA started. The pool assertion aborted particle registration. | 7.281 s | — | 2,545.438 | 275.902 sampled |
| Fog MPM, 2 GiB pool | CUDA started. The pool assertion aborted particle registration. | 6.041 s | — | 2,545.438 | 304.816 sampled |
| B00 3DGS, first 100 iterations | 429 train captures at 959×539. PLY has 217,407 finite Gaussian records. | 60.467 s | 611.430 / 954.000 | 1,590.105 | 5,657.707 |
| B00 2DGS, first 100 iterations | Same captures and Gaussian count. PLY parameters were finite. | 46.030 s | 560.781 / 916.000 | 1,433.008 | 5,552.125 |
| Rain MPM, 4 GiB pool | All 16 ticks. Final active count 320. Last eight ticks took 0.167–0.197 s each. | 26.841 s | — | 4,599.008 | 379.703 sampled |
| Fog MPM, 4 GiB pool | All 16 ticks. Final active count 320. Last eight ticks took 0.111–0.233 s each. | 24.817 s | — | 4,604.082 | 373.910 sampled |
| B00 TSDF, cached RGB-D | All 429 views fused. Guard stopped during mesh extraction at 1.73 GiB host memory available and 8.0 GiB system swap used. | 146.922 s | — | 1,235.008 | 29,900.043 sampled |

Total queue occupancy for thirteen attempts was 342.446 seconds (0.09512 GPU hours),
measured from log creation to terminal publication. NVML samples GPU-wide use
every two seconds. Peak system-wide swap for the B00 static runs was 3.647 GiB.
With warm progress-bar rates of 11.44 and 10.34 iterations/s, B00 3DGS and 2DGS
took about 0.087 and 0.097 s/iteration respectively. The timed child totals
were 54.423 s and 41.449 s including startup. Each ran 99 optimizer steps over
100 rendered iterations, before either method densified. Multiplying the two
warm rates by 30k iterations gives an early-stage scenario of 0.73 h for 3DGS
and 0.81 h for 2DGS before TSDF. Densified training and the remaining stages
need measurements for a local cost range. Under this static scenario, the
2.5 h allocation would leave at most about 1.56 s per update averaged over
the two SDS runs, before counting TSDF, track preparation and rollout.

Each successful 4 GiB fixture produced 63,552 bytes of per-tick arrays and a
65,372-byte restart checkpoint. The actual SDS track reader verified all 16
hashes, active IDs, previous-tick correspondences and finite velocities per
effect. The manifest SHA-256 values are
`ff8598b82f5807905ca54b96a15f700bca030555029c9f8e8ac04bad94c0cdaa` (rain) and
`825f370db85e603b45d815dc50c93b4527fa8d64024e813f28f7eb3e2240c78d` (fog).

| B00 diagnostic artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `b00-3dgs-100/point_cloud/iteration_100/point_cloud.ply` | 53,918,467 | `5eaf6f465820576632e838cb49b09958034101f8c380dd458d6b36bfa843a17e` |
| `b00-3dgs-100/chkpnt100.pth` | 156,542,099 | `b5053bc3a76d0155cdcace334f5ab9c51689118178e62e0fef305d09eca6de58` |
| `b00-2dgs-100/point_cloud/iteration_100/point_cloud.ply` | 53,048,816 | `6c313d0ce19f198a455ac5d4fb8b5360c7866635445f340397d133d2a14abce0` |
| `b00-2dgs-100/chkpnt100.pth` | 153,932,756 | `b5cb58abbcd9a12899bef1270268b3c4841705323deba6601e8efa7c4baa0cfc` |

`b00-tsdf-100` uses the short 2DGS checkpoint to measure diagnostic meshing.
The voxel and signed-distance truncation are 0.004 and 0.02 in scene units.
Use 5.587 scene units for depth truncation (80 m at the pinned B00 scale).
The retry streams RGB-D through the same Open3D fusion in the same view order,
and releases capture RGB tensors before fusion. A two-view CPU Open3D fixture
with an alpha mask gave exact agreement with cached fusion for 4,500 vertices,
8,732 triangles and all vertex colors.
Mesh fidelity and the production truncation remain open until the proxy QA.

Each smoke stage uses an exclusive shared-queue allocation and a 14-minute
process deadline. The wrapper records NVML total usage, nvidia-smi snapshots,
Torch allocated/reserved, RSS, swap, and wall seconds. It applies a Torch
allocation limit with one GiB for external allocations and watches the 13 GiB
WSL boundary. The first stage tests each
static extension and the independent rain/fog Taichi fixtures. Then each
small-SDS run executes 3 updates and compares batch and sequential CFG on the
first update. Full-shape probes require a real B00 NHT RGB/proxy cache and late
MPM ticks with measured particle counts. [Smoke driver](smoke_stage.sh)

| Stage | GPU hours from the design's hypothetical rates | Required local measurements |
| --- | --- | --- |
| Static 3DGS 30k | 0.33–1.00 | seconds/update at warmed/densified shape, peak, PLY and checkpoint bytes |
| 2DGS 30k and TSDF | 0.58–1.75 | seconds/update and separate mesh time, peak, TSDF and PLY bytes |
| Rain MPM 500 ticks | 0.03–0.17 | seconds/tick at the live late count, warm compilation, peak and track bytes |
| Fog MPM 500 ticks | 0.08–0.42 | same measurements at the larger live count |
| Rain Video-SDS 1,000 updates | 0.83–1.67 | late-clip seconds/update, allocated/reserved and total VRAM, host RSS/swap |
| Fog Video-SDS 1,000 updates | 0.83–1.67 | late-clip seconds/update, allocated/reserved and total VRAM, host RSS/swap |
| Rollout and capture-cache preparation | Pending | seconds/episode and capture, peak and cache bytes |
| Still images, 512 each | 0.10–0.58 | seconds/image and peak at 959×539, JPEG bytes and proxy hit QA |

The hypothetical subtotal is 2.8–7.3 GPU hours before rollout, capture cache,
smoke and per-episode track preparation. Measurements must establish the
revised estimate before committing any preparation against the 2.5 GPU-hour
W2 allocation and the combined 6 GPU-hour allowance. If measured cost fits,
split static training and MPM at saved checkpoints, run TSDF and RGB cache as
separate jobs, split Video-SDS at optimizer updates and render the 32 fixed QA
views. Preparation jobs are limited to roughly one hour each. The four-method
QA decision gates the 1,024 training renders.

## Run-local CPU tests

Set `I2710_LETITSNOW_SOURCE` to the pinned checkout and run from the repository
root.

```bash
export PYTHONPATH=knowledge/runs/run-court-weather-sun-letitsnow:knowledge/runs/run-court-weather-sun-generation:.
export CUDA_VISIBLE_DEVICES=''
.venv/bin/python -B -m pytest -q -n 0 --durations=10 \
  knowledge/runs/run-court-weather-sun-letitsnow \
  knowledge/runs/run-court-weather-sun-generation/test_composite.py \
  tests/unit/synthetic_data_generation/dataset/court/test_metric_scene_boundary.py::test_captured_and_planned_cameras_round_trip_at_nht_boundary
```
