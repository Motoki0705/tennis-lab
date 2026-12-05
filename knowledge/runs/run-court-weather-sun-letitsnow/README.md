# B00 Let it Snow! weather generation

This run implements derived W2 for the noncommercial research ablation in
[#2710](https://github.com/Motoki0705/tennis-lab/issues/2710). The rain and fog
pipelines use the upstream MPM solver and moving neural dynamics with
CogVideoX-2B Video-SDS. The ground transform comes from the accepted court-000
alignment. The [scene export](https://github.com/Motoki0705/tennis-lab/pull/3193) and
[weather generation contract](../run-court-weather-sun-generation/README.md)
define the inputs and common output layers.

Both effects finished the original small Video-SDS and 259-tick B00 MPM
probes. The production capture cache is complete with the shared weather
proxy. Full-shape Video-SDS preparation uses the meiji-ia A100 and the
unchanged encoder. [Production preparation](#production-preparation-on-the-shared-proxy)

## Verification design

| Contract | Failure | Smallest check |
| --- | --- | --- |
| Court-000 origin and y-up axes map to the fixed NHT world, and full K survives letterboxing and raster sampling | Transposed rotation, doubled scale or half-pixel error | Run-local CPU checks of asymmetric points and known pixel centers. Reuse `test_metric_scene_boundary.py::test_captured_and_planned_cameras_round_trip_at_nht_boundary`. GPU static raster smoke checks pixel support and gradients. |
| Train capture split and exact edited IDs/teachers survive the filesystem boundary | A held-out capture or another sample's RGB is consumed | Small run-local manifest and hash fixtures. Reuse the common frozen view and shard tests. |
| Track IDs preserve correct previous positions and birth velocity, and collision IDs never enter the visible rain layer | Position matched by row and a newly emitted particle starts at origin | Vendor CPU tests with nonconsecutive IDs. Rain/foam suppression is checked on the collision tick. Paired MPM continuation smoke checks persisted state. |
| Recurrent physics losses and Video-SDS reach moving parameters for both effects | Invalid gradient, silent GradScaler skip, or missing optimizer schedule and RNG on resume | Small GPU clips, then both effects at 9 frames, 720×480 and representative late ticks. Check actual parameter change and the next update after resuming. |
| Encoder memory changes preserve the sampled latent and the SDS RGB gradient | Numeric changes from a different convolution kernel or accumulation order, or treating an unmatched RNG draw as an encoder effect | CPU tests for convolution overlap, gradient, layout and the comparison rule. Independent 5-frame 352×240 GPU processes share a frozen RGB clip, check the actual timestep and noise, and compare candidate differences with the spread across three baseline runs. |
| Weather RGB uses the same display-linear, depth-gated composition as W1 | Hidden rain behind a surface contributes or alpha gradients omit transmittance | Use the common `test_composite.py` nodes. GPU fixture has particles in front of and behind a planar proxy and compares opacity gradients to finite differences. |
| Rain's dynamic scaler preserves Adam state on overflow while advancing the schedule | A nonfinite intermediate stops training before AMP can skip, or a skip is recorded as a parameter update | CPU GradScaler with a known Inf gradient, the existing checkpoint-resume test, and a segment-log fixture that checks the attempted step and scaler transition. |
| All 512 fog edits retain their frozen assignments and JPEG hashes | A later shard silently drops an ID or reuses a JPEG from a different invocation | CPU shard inventory and tampered-JPEG tests, the existing strength statistics tests, and the full fog inventory check after rendering. |

CPU fixtures are small and target at most a few seconds per case. GPU tests use
exclusive queue reservations with a 15-minute timeout per smoke job.

## Sources and changes

| Source | Upstream revision | Fork branch and revision | License and changed files |
| --- | --- | --- | --- |
| Let it Snow! | `dd02634adf2f6d6a847c1861729f6f221876ec34` | [`tennis-lab-i2710`](https://github.com/Motoki0705/let-it-snow/tree/tennis-lab-i2710), [`121dd332e68f4f4a9e4506edcc2a42bcf09df194`](https://github.com/Motoki0705/let-it-snow/commit/121dd332e68f4f4a9e4506edcc2a42bcf09df194) | MIT at root. Inria noncommercial research and evaluation terms for the bundled rasterizer and `simple-knn`. Taichi Elements upstream MIT. The table below and [vendor.json](vendor.json) list the fork changes. |
| Let it Snow! static fit and local MPM | Same upstream as the SDS fork | [`ecc27a60cd724fd6f38284cbfd9483dcd72ab5c0`](https://github.com/Motoki0705/let-it-snow/commit/ecc27a60cd724fd6f38284cbfd9483dcd72ab5c0) | `train.py` saves the original learning schedule, optimizer state, decoder, camera stack and RNG at segment boundaries. Its continuation uses the static checkpoint reader in `weather_state.py` for the fit's NumPy scalars. |
| 2D Gaussian Splatting | `f3e3b9fa67bbd1c75e05167ff37391d8dab2a678` | [`tennis-lab-i2710`](https://github.com/Motoki0705/2d-gaussian-splatting/tree/tennis-lab-i2710), [`4fa2e12c1a3c8ea7443a4eb2478db2e495ac7438`](https://github.com/Motoki0705/2d-gaussian-splatting/commit/4fa2e12c1a3c8ea7443a4eb2478db2e495ac7438) | Inria noncommercial research and evaluation terms. `scene/cameras.py`, `scene/dataset_readers.py`, `utils/camera_utils.py` carry the COLMAP principal point into the renderer and TSDF camera projection. `render.py`, `utils/mesh_utils.py` and `utils/tsdf_region.py` stream RGB-D inside the registered court-space box and count the Open3D block indices before extracting the mesh. `.gitmodules` and the surfel gitlink pin the CUDA 13 build fix. `simple-knn` uses the upstream gitlink recorded in [vendor.json](vendor.json). |
| 2DGS surfel rasterizer | `e0ed0207b3e0669960cfad70852200a4a5847f61` | [`tennis-lab-i2710`](https://github.com/Motoki0705/diff-surfel-rasterization/tree/tennis-lab-i2710), [`72b0edd385d823f99b1733ec56eeda5ed763320e`](https://github.com/Motoki0705/diff-surfel-rasterization/commit/72b0edd385d823f99b1733ec56eeda5ed763320e) | Inria noncommercial research and evaluation terms. `cuda_rasterizer/rasterizer_impl.h` includes `<cstdint>` for the fixed-width types used during CUDA 13 compilation. |
| CogVideoX-2B | [`1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01`](https://huggingface.co/zai-org/CogVideoX-2b/tree/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01) | Z.ai model in the standard Hugging Face cache | Apache-2.0. The model and T5 weights stay frozen. The pinned safetensors total 12.83 GiB. |

| Let it Snow! files | Derived-W2 change and relation to the public implementation |
| --- | --- |
| `scene/dataset_readers.py`, `scene/cameras.py`, `utils/camera_utils.py`, `weather_camera.py` | Use full PINHOLE intrinsics. The new camera manifest carries NHT camera-to-world, native size, application rectangle, and clip bounds. The CUDA projection puts integer samples at pixel centers. The SDS raster preserves B00 aspect and principal point within a 720×480 padded clip. |
| `weather_io.py`, `configs/rain.json`, `effects/{rain_effect,fog_effect,moving_weather,__init__}.py`, `models/gaussian_matrices.py` | Validate nested `appearance` fields and normalize scalar scales to three components. Use the public `GaussianMatrices` network and regularizers for both effects. Join trajectories by ID, reset births to their first observed position with zero initial displacement and detach state between ticks, as in the public optimizer. Compact per-tick active rows avoid allocating recurrent state for all historically emitted particles. The rain prompt omits wetting. Retired IDs stay in the MPM ledger and receive zero visible opacity. The fixed path has no `gm_fallen` branch for either effect. Use `--bg_path ""`. Legacy raw fog is available as a diagnostic. |
| `simulate.py`, `weather_simulate.py` | Use the public MPM solver and emission defaults with seeded NumPy and Taichi, an explicit CUDA pool and per-tick mmap arrays for active and retired IDs. For the registered domain, derive the floor from court-000 in the tennis-lab adapter and set its grid height to `0.05`. Keep the official rain stopping rule and track IDs. Horizontal fog uses an inside-domain rule because a near-zero vertical displacement is normal for fog. Snapshot particle, plasticity and affine fields, solver time and emission RNG for resumption. |
| `optimize.py`, `weather_optimize.py`, `weather_state.py`, `guidance/{cogvideox_guidance,fixed_weather}.py` | Run 9 frames at 720×480 and 1,000 optimizer updates, Adam `1e-4` with cosine, guidance `100`, and timestep range `20..980` annealed to upper bound `740`. The absolute update counter fixes the schedule across segments. Save optimizer, scheduler, scaler, RNG and timestep. Use the public BF16 CogVideoX weights and FP16 autocast. Encode T5 on CPU once per prompt and cache the result. Component and sequential transformer offload are exclusive. An optional VAE checkpoint wrapper carries the temporal convolution caches explicitly during recomputation. The bounded raster backward replays each detached recurrent frame against the SDS RGB gradient and the same adaptive physics and appearance losses. |
| `weather_repeatability.py`, `weather_optimize.py` | In the small diagnostic, freeze the rendered RGB and RNG once per effect. Record the actual latent, diffusion noise fingerprint, timestep and RGB gradient in each process. The replay shares the production guidance path and exits before an optimizer update. |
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
The Let it Snow! wheels were built at `0eb08d9de999a0d7bef2cbbf101e374949cee320`.
The subsequent VAE batching fix changes only Python guidance code.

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
| Rain Video-SDS, 5 frames at 352×240 | Loaded in 34.756 s and cached T5. VAE failed before the first update. | 50.255 s | 448.808 / 482.000 | 921.438 | 16,774.848 |
| Fog Video-SDS, 5 frames at 352×240 | Loaded in 36.263 s and cached T5. Same VAE failure and zero updates. | 54.499 s | 448.808 / 482.000 | 921.438 | 17,144.543 |
| B00 TSDF, streamed RGB-D | All 429 views fused. Parent cancelled during mesh extraction. | 212.178 s | — | 1,238.094 | 27,259.344 sampled |
| B00 TSDF, registered common box | All 429 views fused. Post-processed mesh has 669,820 vertices and 1,133,806 triangles. | 87.861 s | 258.222 / 724.000 | 1,227.438 | 5,385.523 sampled |
| Rain Video-SDS, five-frame VAE fix and CFG diagnostic | Finite RGB gradient and loss 306.372 at batch CFG. The sequential gradient differed by 11.93% relative L2 and the diagnostic stopped before the particle update. | 51.868 s | 7,919.219 / 10,010.000 | 10,463.438 | 8,123.871 |
| Fog Video-SDS, five-frame VAE fix and CFG diagnostic | Finite RGB gradient and loss 476.409 at batch CFG. The sequential gradient differed by 9.47% relative L2 and the diagnostic stopped before the particle update. | 50.338 s | 7,919.219 / 10,010.000 | 10,463.438 | 8,147.469 |
| Rain Video-SDS, 5 frames at 352×240, batch CFG | Three updates passed. Finite losses and nonzero appearance, motion and RGB gradients. Warm updates took 4.081 and 4.313 s. | 78.813 s | 7,920.839 / 10,012.000 | 10,465.438 | 9,534.098 |
| Fog Video-SDS, 5 frames at 352×240, batch CFG | Three updates passed with the same checks. Warm updates took 4.074 and 4.493 s. | 69.355 s | 7,920.839 / 10,012.000 | 10,465.438 | 9,014.598 |
| B00 NHT cache, first launch | Public request validation rejected an absolute executable path passed as a string. The renderer never launched. | 34.603 s | — | 274.340 | 1,241.367 sampled |
| B00 rain MPM, 259 ticks | Production emission rate, 36,544 peak active particles. Late 50 ticks p10/p50/p90 0.134/0.156/0.225 s. | 106.224 s | — | 4,595.438 | 402.305 sampled |
| B00 fog MPM, 259 ticks | Production emission rate, 629,496 peak active particles. Late 50 ticks p10/p50/p90 0.356/0.468/1.040 s. | 173.887 s | — | 4,595.438 | 577.785 sampled |

Total queue occupancy for twenty-four attempts was 1,312.326 seconds (0.36453 GPU hours),
measured from log creation to terminal publication. NVML samples GPU-wide use
every two seconds. Peak system-wide swap for the B00 static runs was 3.647 GiB.
With warm progress-bar rates of 11.44 and 10.34 iterations/s, B00 3DGS and 2DGS
took about 0.087 and 0.097 s/iteration respectively. The timed child totals
were 54.423 s and 41.449 s including startup. Each ran 99 optimizer steps over
100 rendered iterations, before either method densified. Multiplying the two
warm rates by 30k iterations gives an early-stage scenario of 0.73 h for 3DGS
and 0.81 h for 2DGS before TSDF. Densified training and the remaining stages
need measurements for a local cost range. Under this static scenario, the
2.5 h allocation would leave at most about 1.07 s per update averaged over
the two SDS runs, before counting TSDF, track preparation and rollout.

Each successful 4 GiB fixture produced 63,552 bytes of per-tick arrays and a
65,372-byte restart checkpoint. The actual SDS track reader verified all 16
hashes, active IDs, previous-tick correspondences and finite velocities per
effect. The manifest SHA-256 values are
`ff8598b82f5807905ca54b96a15f700bca030555029c9f8e8ac04bad94c0cdaa` (rain) and
`825f370db85e603b45d815dc50c93b4527fa8d64024e813f28f7eb3e2240c78d` (fog).

Diffusers 0.30.3 uses eight samples per VAE encode chunk. With five frames its
loop builds an empty list and fails before evaluating the loss. The fork sets
the diagnostic chunk to the VAE's temporal compression group of four, so the
initial leftover frame joins the same encode call as the other four. The
9-frame configuration retains the pinned chunk of eight. A CPU fixture of
the actual Diffusers VAE reproduced the exception, then verified finite
nonzero RGB gradients with internal schedules of `5/4` and `9/8`. Latents and
gradients agreed exactly with encoding each entire clip as one chunk. The
two GPU jobs produced finite `[2, 226, 4096]` BF16 T5 cache entries of 3,704,681 B
each. GPU SDS loss, particle gradients, optimizer updates, and peak VRAM during
backward for production clips remain unmeasured. The capped five-frame retries
verified the VAE fix through RGB backward. The independent optional CFG
comparison rejected equivalence, so follow-up uses the standard batch CFG and
keeps the measured gradient differences as evidence. The three-component
pipeline reload took 9.433 s for rain and 8.984 s for fog. Re-encoding the
two prompts once with the pinned BF16 T5 on CPU gave exact tensor agreement
with both cached entries (60.980 s cumulative, peak RSS 11.63 GiB).
[Cache reproduction](verify_t5_cache.py)

Batch CFG completed all six small-clip updates. The recorded GradScaler scale
remained at 128 with every optimizer step and appearance weight change
confirmed. Both final checkpoints had finite moving weights and Adam step 3.
The 332,776-byte rain and fog checkpoints have SHA-256
`a9183a5f68ffbbb61fca5a295650d61be919abf6bf9f63b3c33851402100d6fd` and
`fa6188511088eec37257e032d738d4bcb578bad6bd47c98cfbe87464f26e533e`.

| B00 diagnostic artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `b00-3dgs-100/point_cloud/iteration_100/point_cloud.ply` | 53,918,467 | `5eaf6f465820576632e838cb49b09958034101f8c380dd458d6b36bfa843a17e` |
| `b00-3dgs-100/chkpnt100.pth` | 156,542,099 | `b5053bc3a76d0155cdcace334f5ab9c51689118178e62e0fef305d09eca6de58` |
| `b00-2dgs-100/point_cloud/iteration_100/point_cloud.ply` | 53,048,816 | `6c313d0ce19f198a455ac5d4fb8b5360c7866635445f340397d133d2a14abce0` |
| `b00-2dgs-100/chkpnt100.pth` | 153,932,756 | `b5cb58abbcd9a12899bef1270268b3c4841705323deba6601e8efa7c4baa0cfc` |

`b00-tsdf-100` uses the short 2DGS checkpoint to measure diagnostic meshing.
The voxel and signed-distance truncation are 0.004 and 0.02 in scene units.
Use 5.587 scene units for depth truncation (80 m at the pinned B00 scale).
The retry streamed RGB-D through the same Open3D fusion in the same view order
and released capture RGB tensors before fusion. A two-view CPU Open3D fixture
with an alpha mask gave exact agreement with cached fusion for 4,500 vertices,
8,732 triangles and all vertex colors. On B00, the recorded peak process RSS
was 26.62 GiB before cancellation. Host memory available fell to 2.78 GiB and
system swap use reached 7.21 GiB. Mesh extraction is incomplete in both runs.

### B00 TSDF capacity estimates

Open3D 0.18 allocates a full 16³ `TSDFVoxel` block for each touched block index
in the signed-distance band. At 0.004 scene units per voxel this gives a
0.0573 m voxel edge and 0.9164 m block edge at the pinned 0.06983810646574976
scene units per metre. Use 48 bytes per voxel for x86-64 index, color, TSDF and
weight storage with alignment. Triangle extraction adds an edge index and
mesh buffers while the TSDF blocks remain resident. [Open3D block allocation and mesh extraction](https://github.com/isl-org/Open3D/blob/v0.18.0/cpp/open3d/pipelines/integration/ScalableTSDFVolume.cpp) · [TSDF voxel layout](https://github.com/isl-org/Open3D/blob/v0.18.0/cpp/open3d/pipelines/integration/UniformTSDFVolume.h) · [Voxel base layout](https://github.com/isl-org/Open3D/blob/v0.18.0/cpp/open3d/geometry/VoxelGrid.h)

To estimate a spatial cap, mask RGB-D samples outside the court-space box
before integration. Transform its corners with the pinned alignment into NHT
world coordinates, expand the enclosing box by 0.02 scene units, and count the
integer `floor(coordinate / (16 * voxel_size))` indices inclusively along each
axis. Multiply the three counts by 4,096. The RSS column uses a sizing model
of 2 GiB fixed plus twice the raw voxel bytes to budget for the extraction
buffers. That multiplier is a planning assumption. Results depend on surface
coverage and mesh complexity. At 8 GiB this model budgets at most 16,384
blocks (67.11 million voxels), before allowing for any extra headroom.

| Masked box width × length × height in m | Voxel edge in scene units / m | Depth cap in scene units / m | Allocated-voxel bound | Modeled mesh-phase RSS |
| --- | ---: | ---: | ---: | ---: |
| 20 × 32 × 4, centered on court-000 | 0.004 / 0.0573 | 3.143 / 45 | 40.26 M | 5.60 GiB |
| 24 × 40 × 6, centered on court-000 | 0.005 / 0.0716 | 3.492 / 50 | 41.53 M | 5.71 GiB |
| 50 × 80 × 12, provisional staging region | 0.004 / 0.0573 | 5.587 / 80 | 565.00 M | 52.52 GiB |
| 50 × 80 × 12 at coarser resolution | 0.009 / 0.1289 | 5.238 / 75 | 52.84 M | 6.72 GiB |
| 20 × 32 × 4 per tile with one block of overlap on each face | 0.004 / 0.0573 | 5.587 / 80 | 56.77 M | 7.08 GiB |

The compact boxes have a lower face 0.5 m below court-000. The staging box
starts at the court floor. The maximum camera Z of the compact, extended and
staging boxes was 43.74, 47.84 and 71.65 m respectively across all 429 frozen
train poses. The depths in the table cover those corners. Tile sizing uses the
worst grid alignment. Keeping the original voxel edge over a wider region
would require processing tiles separately, with overlap and seam checks.
The coarse whole-region option requires checks of the net and fence coverage.

With depth clipping alone, a sensitivity calculation scales the sampled
`26.62 - 2` GiB dynamic RSS at 80 m by `(depth / 80)^2` to `(depth / 80)^3`.
This gives 3.30–5.46 GiB at 30 m, 5.08–8.16 GiB at 40 m and 8.01–11.62 GiB at
50 m including fixed RSS. Dense or widely separated surfaces can exceed this
extrapolation. At 40 m only 414 of the 429 cameras put every compact-box corner
within the depth cap. A pre-fusion court-space mask with a block-count check
gives a separate spatial bound while preserving all compact-box depths at
45 m.

### Registered common-box TSDF

The parent selected the exact W1 weather box derived by `scene_geometry()`.
In court-000 metre coordinates its minimum is `(-23.408125, -18.710775, 0)`
and maximum is `(10.140393, 18.721036, 9.499944)`. The modeled RSS with 0.004
scene-unit voxels is 13.10 GiB, so the registered recipe uses 0.005 (7.16 cm).
The exact shared box without a below-floor extension bounds the grid at
15,504 blocks and gives 7.68 GiB in the sizing model. Adding 0.5 m below the
floor raises that estimate to 8.15 GiB. In the 429 pinned captures the greatest
box-corner depth is 3.234851 NHT units (46.32 m). The recipe uses 46.4 m
(3.240488 NHT units) and an SDF band of 0.02 NHT units.

The plan is derived with [prepare_tsdf.py](prepare_tsdf.py), using the W1 and
common run directories on `PYTHONPATH`. It pins the 429-view COLMAP poses and
2DGS iteration-100 PLY. The resulting `b00-tsdf-plan.json` SHA-256 is
`a7587ddd25ec86c8fdcc8cd0e01f8d037a917eb6b167d2333997d4fcbff501a9`.
The `b00-tsdf-common` smoke stage masks depth before RGB-D creation and counts
the union of the blocks Open3D touches from its stride-4 depth samples and
SDF band. A CPU plane fixture with the same path fused 32 blocks and yielded
1,599 vertices and 3,040 triangles inside the test box. The stage writes
`w2-smoke-results/b00-tsdf-common/fuse_post.ply` in NHT world coordinates and
`receipt.json` with its digest and block count. The common-box run counted
9,218 allocated blocks (37,756,928 voxels) and took 87.861 s of queue occupancy.
The sampled process RSS peak was 5.26 GiB. The scope charged 6.02 GiB at peak
and recorded zero memory limit and OOM events. The mesh is 32,824,888 bytes.
Its SHA-256 is `3f85120cf6d6486d1670ad9f2b55483f543869f599d6737680ebf1c342240b64`.
For W1's `court_weather_sun_proxy_v1` export, the handoff path from this
worktree root is
`outputs/court_detection/campaign/weather-sun-ablation-v1/w2-smoke-results/b00-tsdf-common/fuse_post.ply`.
The corresponding fixed 3DGS sample has 78,537 Gaussian centers inside the
mesh AABB and common weather box, out of 217,407 iter-100 Gaussians.

[prepare_b00_mpm.py](prepare_b00_mpm.py) reuses that mesh and changes the
diagnostic track length from 500 to 259 ticks. Rain emits 1,000 particles every
two ticks and fog emits 5,000 on the same interval. The requested late clip is
ticks 250–258. The probe uses the same ground rotation and origin as W1, in
the MPM y-up frame. Both B00 probes finished from 78,538 stationary particles.
The rain and fog manifests have SHA-256
`35fff087cff00362b15870f8449310720e067147a40a754d779c1f486951ebfb` and
`2550499eb482b4d196c7941c9013048b63ca6cc7bc502490658bdb12d91344b0`.
The 259 tick arrays total 151,175,073 B and 1,745,351,286 B respectively.
Hashes, sorted IDs, active counts and nonzero finite velocities were checked
on the late clip. `b00-nht-probe` caches four fixed training captures at
720×480 and public NHT expected Z for the 32 frozen calibration cameras.
[mesh_qa.py](mesh_qa.py) compares the mesh against the alignment floor and net
plane, and against expected Z in fixed net, post and fence ROIs. These checks
use the 100-iteration diagnostic mesh. The NHT expected Z in these comparisons
is a reference statistic for QA. [Public NHT depth contract](../../../src/synthetic_data_generation/rendering/nht/README.md)

The NHT CLI adapter converts a user-supplied absolute executable path to
`Path`. The literal command name uses the public PATH-lookup form. The
resized captures use `w2-sds-<observed-id>` for the arbitrary-camera request.
The capture manifest records the mapping back to the original capture IDs.
The public client derives expected source and size from the observed scene
inventory for IDs in that inventory. The first resized capture previously
reused its observed ID, so the batch was rejected at the `request_source`
check. The adapter checks every request ID against all 491 observed IDs and
validates the same CLI arguments in the CPU preflight. The 32 calibration
requests use their original frozen IDs.

Before submitting a full-shape SDS job, run `smoke_stage.sh` with
`W2_PREFLIGHT=1`, `W2_B00_LATE_TICK=250`, and `W2_B00_CAPTURE_RECEIPT_SHA`
from the NHT job's `b00_nht_cache_published` log event. The preflight reads
the four fixed backgrounds and proxy arrays, the nine late MPM ticks and
the T5 cache with the actual SDS readers on CPU. The job checks the same
receipt and its two manifest hashes at launch. The full-shape probes use
batch CFG, VAE block checkpointing and CPU storage for saved autograd
activations. The mesh QA summary follows atomic publication of the capture
cache.

The prior NHT attempt `i2710-w2-b00-nht-qa-v2` occupied 62.213 s and peaked
at 2.40 GiB total VRAM. The two dependent SDS launches found no cache and
occupied 1.855 s in the queue before exiting without GPU initialization.
The successful NHT and mesh QA job occupied 110.259 s with a sampled 2.40 GiB
GPU total and 2.08 GiB peak RSS. It produced four 720×480 capture inputs and
all 32 fixed calibration references. The queue-logged receipt SHA-256 is
`58db7c7cce9943902cae78d8d971fa4db9f387d0e1cc95e012c265252eac5689`.
We checked the hashes of the receipt, both manifests, all RGB and proxy files,
all 32 reference rasters, and the frozen views and ROI masks. [Hashes and queue ledger](cost-evidence.json)

| Calibration ROI, 32 views | Mesh hits / ROI pixels | Median across views of p95 absolute camera-Z error |
| --- | ---: | ---: |
| Court floor vs alignment plane | 4,070,751 / 6,109,924 | 0.873 m |
| Net body vs NHT expected Z | 458,343 / 579,245 | 4.919 m |
| Post candidate vs NHT expected Z | 24,119 / 43,972 | 9.822 m |
| Fence candidate vs NHT expected Z | 152,179 / 507,840 | 7.549 m |

The net plane probe found 44,159 pixels (7.6%) within two voxels (14.3 cm)
normal to the plane, 400,708 (69.2%) beyond that tolerance behind it and
120,902 (20.9%) with no mesh hit. Per-view near-plane coverage was 2.9% to 28.7%.
The diagnostic mesh misses much of the net plane and may omit short-range
occluders. NHT expected Z and the post and fence candidate ROIs are diagnostic
references. Mesh acceptance and the 32-view weather-image QA remain pending.
[Per-view mesh QA](mesh-qa-evidence.json)

### Court-000 floor depth

The initial -0.21 m figure is the median across views of the mesh error
against the alignment floor. The follow-up reuses the same 32 held-out
views and compares both depths to court-000's aligned `z=0` plane. The
5,888,224 floor ROI pixels exclude the projected net body and post
candidates. The signed error is `source camera Z - plane camera Z`, in
metres. Negative values place the source hit closer to the camera.

| Source and support | Valid / ROI pixels | Coverage | Signed p50 / p95 | Absolute p95 |
| --- | ---: | ---: | ---: | ---: |
| TSDF, all valid | 3,856,669 / 5,888,224 | 65.50% | -0.167 / -0.056 m | 0.662 m |
| NHT expected Z, all valid | 5,888,224 / 5,888,224 | 100.00% | +0.605 / +2.539 m | 2.630 m |
| TSDF, paired | 3,856,669 / 5,888,224 | 65.50% | -0.167 / -0.056 m | 0.662 m |
| NHT expected Z, paired | 3,856,669 / 5,888,224 | 65.50% | +0.609 / +2.526 m | 2.645 m |

TSDF is closer on the shared floor pixels by both absolute p50 and p95.
Its paired p95 is smaller in all 32 views. TSDF coverage ranges from 19.9%
to 87.2%. The agreed shared proxy uses the analytic court-000 `z=0` floor
inside the court support and clip bounds, plus TSDF for above-floor structures.
The net contributes no particle or fog occlusion. For W1 fog, the nearer hit
sets the path length on those rays. W2 MPM already imposes a sticky plane at
the aligned y-up floor. Its stationary 3DGS point selection uses the mesh
AABB, so a collision-input change needs to preserve or repin the domain and
tracks. Implementation is deferred to the budget decision.
[Court-000 evidence](floor-depth-evidence.json)

Each smoke stage uses an exclusive shared-queue allocation and a process
deadline of at most 14 minutes. Non-SDS stages use a verified cgroup
`MemoryMax=10G`, an 8 GiB process RSS guard and disabled cgroup swap. The
CogVideoX stages use `MemoryMax=18G`. The wrapper records the cgroup peak
and memory events, NVML total usage, nvidia-smi snapshots,
Torch allocated/reserved, RSS, swap, and wall seconds. It applies a Torch
allocation limit with one GiB for external allocations and watches the 13 GiB
WSL boundary. The first stage tests each
static extension and the independent rain/fog Taichi fixtures. Then each
small-SDS update probe runs 3 updates with batch CFG. Full-shape probes need
a real B00 NHT RGB/proxy cache and late
MPM ticks with measured particle counts. [Smoke driver](smoke_stage.sh)

## Measured cost and preparation decision

The full-shape rain trial used 9 frames at 720×480, tick 250, batch CFG,
the cached T5 embeddings and a three-update diagnostic stop. At the first
update the VAE encoder `conv3d` requested **20.02 GiB** and raised CUDA OOM.
Torch live allocation was 6.56 GiB at the failed operation. The process cap
was 11.73 GiB and the device capacity reported 15.90 GiB. The failed allocation
is separate from the 8.80 GiB sampled GPU total peak. Peak Torch allocated /
reserved was 6.72 / 8.50 GiB. Process high-water RSS was 7.85 GiB and the
scope reached 8.43 GiB with zero host OOM events. The job occupied 41.796 s,
completed zero updates and produced no checkpoint. Full-shape seconds per
update and fog's full-shape memory remain unmeasured. [Attempt IDs, metrics and logs to locate](cost-evidence.json)

### VAE memory probes

The runtime is PyTorch 2.9.1+cu130 with cuDNN 9.13. PyTorch's backend selection
excludes cuDNN 9.8–9.14 for contiguous FP16/BF16 3D convolutions with a
nontrivial spatial or temporal kernel. For the first 128-channel 3×3×3 VAE
convolution, a dense FP16 column buffer of 128 × 27 × 9 × 480 × 720 elements
is 20.023 GiB, consistent with the failed allocation. [PyTorch v2.9.1 backend selection](https://raw.githubusercontent.com/pytorch/pytorch/v2.9.1/aten/src/ATen/native/Convolution.cpp)

The 32-row strategy partitions only the convolution. Each band reads the
overlap required by the stride, dilation and kernel. Encoder normalization
still receives the full activation. The cuDNN layout strategy converts the
weights of the first down block's causal convolutions to channels-last 3D
and restores contiguous outputs at those convolution boundaries.

Each strategy is compared against the original on the same rain or fog
video, with fixed RNG for the sampled latent, timestep and diffusion noise.
The initial small-case limits were latent relative L2 ≤0.005, SDS RGB
gradient relative L2 ≤0.05 and cosine ≥0.999. Both use batch CFG, block
checkpointing, model CPU offload and host saved autograd activations.

| Countermeasure, 5 frames at 352×240 | Effect | Latent relative L2 | RGB gradient relative L2 / cosine | Torch allocated / reserved peak GiB | Probe seconds / peak process RSS GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| Unchanged convolution, paired references | Both | Reference | Reference | 7.72 / 9.77 | 4.68–12.29 / 7.36–8.08 |
| 32-row convolutions | Rain | 0.000688 | 0.13863 / 0.99056 | 5.48 / 6.99 | 4.380 / 8.08 |
| 32-row convolutions | Fog | 0.000678 | 0.10779 / 0.99434 | 5.48 / 6.99 | 4.665 / 7.94 |
| cuDNN layout, first down block | Rain | 0.000996 | 0.14605 / 0.98951 | 5.15 / 6.35 | 3.845 / 7.36 |
| cuDNN layout, first down block | Fog | 0.001042 | 0.11750 / 0.99331 | 5.15 / 6.35 | 3.624 / 7.91 |

The small probes time a sampled latent and an SDS gradient, with process RSS
covering both branches of the pair. GPU-wide sampled peaks were 7.48–10.21
GiB. Both memory strategies failed the initial gradient gate.
[Paired timings and peaks](cost-evidence.json)

### Independent reruns of the small-clip comparison

Each effect uses seven fresh processes. An unchanged encoder produces three
reference observations, followed by one observation per memory strategy
and two with strict PyTorch determinism enabled. The processes replay the
same frozen RGB tensor and RNG state from seed 42, tick 10 and the same
camera. Their recorded SDS timestep was 143 and the actual diffusion noise
fingerprints match within each effect. The strict runs use
`CUBLAS_WORKSPACE_CONFIG=:4096:8` and disable cuDNN benchmarking.
[PyTorch deterministic algorithms](https://docs.pytorch.org/docs/2.9/generated/torch.use_deterministic_algorithms.html)

All three unordered reference pairs set the maximum relative RGB-gradient
L2 and minimum cosine for each effect. Every candidate-to-reference pair
must stay within both extrema. Relative L2 divides by the smaller of the
two norms, so either ordering must satisfy the bound. Latent L2 is reported
alongside the gradient comparison.

| Effect | Encoder | Maximum latent relative L2 | Maximum RGB-gradient relative L2 | Minimum RGB-gradient cosine |
| --- | --- | ---: | ---: | ---: |
| Rain and fog, separately | Unchanged, three runs | 0 | 0 | 1.000000 |
| Rain and fog, separately | Unchanged, two deterministic runs | 0 | 0 | 1.000000 |
| Rain | 32-row convolutions | 0.000688 | 0.13864 | 0.99047 |
| Fog | 32-row convolutions | 0.000678 | 0.10779 | 0.99423 |
| Rain | cuDNN layout in the first down block | 0.000996 | 0.14606 | 0.98942 |
| Fog | cuDNN layout in the first down block | 0.001042 | 0.11751 | 0.99319 |

For these two clips, the reference reruns and the two strict reruns are
bitwise identical within their respective groups for the sampled latent
and RGB gradient. Both candidates fall outside the baseline spread for
both effects. The job-level GPU total peaked at 10.273 GiB in the samples
for each effect. Process high-water RSS was at most 7.941 GiB. The rain
and fog jobs occupied 190.525 s and 169.158 s and wrote 41,773,156 bytes
of frozen clip and tensor samples each. Full-shape probing remains gated
on this gradient check. The previous full-shape rain attempt ended at the
20.02 GiB allocation, and its update time and full-shape fog memory are
unavailable. [Pairwise values, input hashes, and per-process resource use](cost-evidence.json)

Use `sds-repeatability-rain` and `sds-repeatability-fog` with the guarded
queue command in the cost evidence. `W2_PREFLIGHT=1` checks the baseline,
both strategies and strict flags on CPU. The summarizer reads the local
tensor samples and checks the sampled timestep and noise before comparing.
[Queue stage](smoke_stage.sh) · [Comparison](summarize_sds_repeatability.py)

The 36 attempts through the independent reruns occupied **2,065.447 s
(0.57374 GPU hours)**. This includes failed launches and the cancelled
mesh extraction. This rerun took 359.684 s of exclusive queue occupancy.
The balance within the 2.5-hour W2 allocation is **1.92626 GPU hours**.
The partial p50 scenario plus actual occupancy is 2.770 GPU hours.

The capture-cost probe timed 48 observed B00 cameras in three independent
16-camera NHT calls. The job occupied 40.662 s, with sampled 2.33 GiB GPU
total and 1.65 GiB process RSS. All 48 RGB and camera-Z pairs matched the
manifest and receipt. The 429-view estimate is one observed unassigned
setup cost, 27 times the measured batch p10/p50/p90 wall time, and
`429/48` times the measured proxy raycast time. [Cache timing and pins](cost-evidence.json)

| Remaining stage | Timing basis | p10 / p50 / p90 GPU hours |
| --- | --- | ---: |
| Static 3DGS, 30,000 iterations | 0.093 / 0.130 / 0.237 s/iteration, 217,407 Gaussians | 0.776 / 1.086 / 1.977 |
| Static 2DGS, 30,000 iterations | 0.097 / 0.101 / 0.115 s/iteration, 217,407 Gaussians | 0.811 / 0.841 / 0.955 |
| Common-box TSDF, 429 captures | 87.861 s with diagnostic geometry | 0.024 / 0.024 / 0.024 |
| Rain MPM, 500 ticks | 0.134 / 0.156 / 0.225 s/tick plus launch overhead | 0.025 / 0.028 / 0.037 |
| Fog MPM, 500 ticks | 0.356 / 0.468 / 1.040 s/tick plus launch overhead | 0.061 / 0.077 / 0.156 |
| Extra MPM for frozen training edits | 2 clips per effect, 96 rain and 224 fog ticks with separate launches | 0.062 / 0.069 / 0.107 |
| Capture cache, 429 inputs | 48 timed captures and proxy, three 16-camera calls | 0.069 / 0.071 / 0.089 |
| Video-SDS, 1,000 updates per effect | Full-shape baseline OOM and candidate gradients outside the small reference spread | Unavailable |
| Rollout | 755 rain and 1,786 fog ticks in the current 128-view shard path | Unavailable |
| Training edits | 512 views per effect at 959×539, shared proxy and A0 inputs | Unavailable |
| **Measured-component subtotal** | Static fits, TSDF, MPM and capture cache | **1.828 / 2.197 / 3.347** |
| **Full remaining time** | Needs a working full-shape SDS recipe and rollout / render measurements | **Unavailable** |

The p10/p50/p90 values describe scenario inputs. The static rates are the
inverse smoothed progress rates at iterations 40–100, before densification.
The MPM rates use the last 50 measured tick times in each 259-tick run. The
forecast adds the observed queue time outside those runs' tick events per
independent episode. Calibration and stress episodes each add 12 rain and
28 fog ticks, plus launches. Late densification, reloads, weather QA and
stress rendering remain outside the subtotal. [Exact rates and frozen episode counts](cost-evidence.json)

Each full-cost scenario adds `[1000 × (rain + fog SDS seconds/update)
+ 755 × rain rollout seconds/tick + 1786 × fog rollout seconds/tick
+ 512 × (rain + fog seconds/view)] / 3600` to the subtotal. Rollout in the
64-view path would require 1,484 rain and 3,553 fog ticks. Reusing one state
history per train episode would reduce these counts to 96 and 224. The
render rates await an eligible full-shape checkpoint.

## Production preparation on the shared proxy

The initial campaign and W2 GPU-hour limits were lifted on 2026-12-04.
The new execution plan places unchanged Video-SDS on meiji-ia and keeps
the static 3DGS fit, MPM and capture work in the local queue. The local
13 GiB GPU and 8 GiB process RSS guards apply. Production rendering is
gated on the common 32-view geometry QA. [Updated agreement](https://github.com/Motoki0705/tennis-lab/issues/3179#issuecomment-7411562936)

The W1/W2 proxy is the 721,328-face PLY at weather commit
`4388f11923571d28685ce3aa51239a0c5ad914cc` with SHA-256
`6bf532ad3c0050845be4896fe743c69b64e11cd336464ac333ab064de49aa448`.
It includes the aligned analytic floor and above-floor TSDF structures.
The net contributes no occlusion. On the prior 100-iteration point cloud,
the two proxies selected 78,540 and 81,139 stationary MPM points respectively.
The production MPM jobs use the shared proxy and the final static fit.
The existing shared PLY supplies geometry for this stage without a second
W2 2DGS fit or TSDF extraction. [CPU plan and queue IDs](cost-evidence.json)

| Preparation | Observed result or registered stage |
| --- | --- |
| 429-view B00 capture cache | Reused 48 verified RGB arrays, rendered 381, and raycast 429-depth maps with the shared PLY. Queue occupancy 237.065 s, sampled GPU peak 2.324 GiB, sampled process RSS 1.642 GiB. |
| Capture transfer | Verified 860 files totaling 2,372,838,926 B. The 964,566,814 B archive and its sidecar were verified on Drive. LSF CPU job `3548` downloaded it and verified all 860 extracted files on meiji-ia in 119 s. |
| Local static fit | 30,000 iterations reached after the checkpoint reader repair. Verified the final checkpoint and 410,638-Gaussian PLY. |
| Local MPM | Rain and fog completed all 500 ticks with the same final point cloud, frozen domain and shared PLY. |

The cache receipt SHA-256 is
`2c91faaf5ae9cf094344775a031f082205af66f70bb9b9ac80d18eeff76ff021`.
Local queue occupancy through the initial batch was **0.71853 GPU hours**, including
the failed stages. Completed meiji-ia GPU occupancy is **0**.
[Production evidence and archive pins](cost-evidence.json)

### Static fit continuation

The 5,000-iteration stage took 254.031 s of queue occupancy. The peak sampled
GPU memory and process RSS were 1.828 GiB and 5.048 GiB. Its 192,333,678-byte
checkpoint contains 265,438 Gaussians and a remaining camera stack of 148.
The next stage stopped before an optimizer update when weights-only loading
encountered the NumPy `float64` xyz learning rate and spatial scale.

The static continuation reader scopes the two NumPy constructors and the
float64 dtype to its weights-only load. A CPU test checks that the two
scalars retain their values and type, the schedule must advance, and the
allowlist applies only to the static reader. The existing SDS checkpoint
test covers the shared state module. The actual launch arguments and saved
checkpoint passed `W2_PREFLIGHT=1` on CPU for the 5,000-to-10,000 continuation
of the original 30,000-iteration schedule. The completed checkpoint has
SHA-256 `57bc3750a0465ca90e8dc029552bd89016021dbc512836996817086a40d6bbc0`.
A hard link preserves the 5,000-iteration checkpoint as the trainer
replaces the rolling file. The repaired run completed all seven queue
jobs. Each stage verified its predecessor SHA-256 before execution.
The trainer saved a rolling checkpoint every 500 iterations.

| Stage | Gaussians or peak active particles | Queue occupancy | Sampled GPU peak | Sampled RSS peak |
| --- | ---: | ---: | ---: | ---: |
| 5,001–10,000 | 353,620 | 206.584 s | 3.080 GiB | 5.101 GiB |
| 10,001–15,000 | 410,638 | 213.743 s | 3.608 GiB | 5.104 GiB |
| 15,001–20,000 | 410,638 | 195.499 s | 1.781 GiB | 5.008 GiB |
| 20,001–25,000 | 410,638 | 190.699 s | 1.777 GiB | 5.017 GiB |
| 25,001–30,000 | 410,638 | 191.486 s | 1.891 GiB | 5.773 GiB |
| Rain MPM, 500 ticks | 45,909 | 197.131 s | 4.475 GiB | 0.395 GiB |
| Fog MPM, 500 ticks | 1,162,477 | 267.991 s | 4.506 GiB | 0.638 GiB |

Verified the final 296,877,294-byte checkpoint and 101,839,755-byte PLY.
The MPM track arrays occupy 405,443,439 B for rain and 6,305,503,983 B for
fog. The retry batch occupied 1,463.133 s. Cumulative local queue occupancy
is **1.12495 GPU hours** and completed meiji-ia GPU occupancy is **0**.
The remaining GPU estimate requires measured SDS, rollout, and render rates.
[CPU preflight, retry job IDs and terminal stage evidence](cost-evidence.json)

The host reports A100 80 GB PCIe (81,920 MiB), driver 570.195.03. The isolated
SDS runtime verified Python 3.11.15, torch 2.9.1+cu130, torchvision
0.24.1+cu130, cuDNN 9.13 and Diffusers 0.30.3. The local vendor uses
Python 3.11.17, nvcc 13.0 and `sm_120`. On meiji-ia, nvcc 13.2.86
built both wheels and cuobjdump found native `sm_80` code. LSF CPU job
`3545` stopped at the Taichi import because its wheel requires GLIBC 2.32.
Job `3547` verified the actual SDS CLI and checked the VAE, transformer
and scheduler against the local CogVideoX-2B SHA-256 pins in 207 s. T5
embeddings travel with the effect inputs. Taichi MPM runs locally.
[NVIDIA RHEL 8 package index](https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/) · [Runtime preparation](prepare_meiji_sds.sh) · [Model SHA-256 pins](sds-model.sha256.txt)

The A100 launcher uses the default Torch allocator and the unchanged
9-frame 720×480 computation with batch CFG, the same precision, encoder
checkpointing and model offload. The earlier one-update rain diagnostic
passed input verification in LSF CPU job `3550`. Its four camera views
came from the shared cache and its motion came from the earlier 259-tick
rain smoke.

The production transfer packages the final static PLY with both 500-tick
trajectories and their frozen configurations. The package validates the
point cloud, proxy and floor pins as well as every track file. Drive
verified the 4,397,859,392-byte archive and its SHA-256 sidecar under
`data/court_detection/weather-sun-ablation-v1/` using the name
`w2-sds-production-e8000eaabc33`. The transfer job ended with exit 255
when SSH could not resolve `meiji-ia`. After connectivity returned, LSF CPU
job `3551` downloaded and verified the archive and all 1,013 input pins in
339 s. It reused the pinned 429-view capture cache and T5 embeddings. The
actual SDS parser accepted ticks 491–499 for both effects. This window
reaches near the peak particle count.
[Transfer job and Drive receipts](cost-evidence.json)
[Package inputs](package_sds_production.py) · [Stage and verify on meiji-ia](stage_meiji_sds_production.sh)

Exclusive LSF jobs `3552` (rain) and `3553` (fog) completed three updates each.
Both have an LSF dependency on `3551` and check the matching CPU receipts
before launching the unchanged encoder. The three-step checkpoints and
Drive hash receipts matched.
[A100 pilot entry point](meiji_sds_smoke.sh) ·
[Check the LSF dependency outputs](meiji_sds_after_stage.sh) · [Input pins and run status](cost-evidence.json)

| Effect | Warm seconds per update | Torch allocated / reserved peak | Device memory sampled peak | Process RSS peak | Pilot checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rain | 4.719–4.771 | 51.426 / 68.574 GiB | Sample missed update peak | 7.740 GiB | 2,338,792 B |
| Fog | 7.270–7.329 | 51.475 / 73.986 GiB | 76,301 MiB | 8.134 GiB | 51,467,816 B |

The two measured jobs used 407 s of exclusive LSF wall time, or
0.11306 GPU hours. The minute-resolution sampler missed the rain peak.
Production records device memory at 500 ms intervals.

The production chain uses a fresh seed-42 run for each effect and samples
9-frame clips at the native 720×480 SDS size. Rain has two 500-update
intervals (LSF `3556 → 3559`). Fog has intervals of 333, 333 and 334 updates
(LSF `3557 → 3560 → 3561`). Continuations verify the preceding stage's
checkpoint SHA and restore its optimizer,
scheduler, scaler and RNG. The runner transfers continuation checkpoints
every 25 updates and at the end of each interval. Every allocation has a
60-minute wall limit.
[A100 continuation script](meiji_sds_segment.sh) · [Checkpoint publication](meiji_sds_progress.py)

#### Results after the workstation restart

The 03:30 JST workstation restart interrupted the local LSF monitor
(exit 143). All four local calibration MPM jobs had already completed
500 ticks. Their frozen seeds, manifest SHA-256s and all 2,000 track-file
SHA-256s matched. The largest assigned QA tick is 15. The renderer consumes
only the required prefix of each complete episode.

| Calibration MPM episode | Mean s/tick | Queue seconds | GPU peak GiB | Process RSS GiB | Track bytes | Peak particles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rain weak | 0.175 | 101.459 | 4.475 | 0.420 | 406,076,862 | 45,512 |
| Rain medium | 0.172 | 101.814 | 4.599 | 0.431 | 406,761,756 | 45,777 |
| Fog weak | 0.430 | 294.438 | 4.506 | 0.692 | 6,304,555,497 | 1,162,213 |
| Fog medium | 0.442 | 316.088 | 4.506 | 0.699 | 6,305,696,238 | 1,162,301 |

The A100 jobs reached their terminal states independently of the workstation.
Only fog updates 1–333 finished and published results. Drive's manifest and
the server copy matched. The 51,467,816 B fog checkpoint read on CPU with
weights-only loading and contains step 333, the 1,000-update plan and the
optimizer, scheduler, scaler and RNG states.
The local renderer's CPU check loaded the fog motion weights in diagnostic
mode and confirmed that the production entry rejects a partial checkpoint.
[Checkpoint SHA-256, Drive path and LSF timings](cost-evidence.json)

| LSF job | Interval | Exit | Allocated seconds | Observed result |
| --- | --- | ---: | ---: | --- |
| `3556` | Rain 1–500 | 1 | 33 | Supervisor raised `ValueError` in `_fileobj_to_fd` during preflight |
| `3557` | Fog 1–333 | 0 | 2,165 | Mean 5.935 s/update, Torch peak 51.475 GiB allocated and 69.240 GiB reserved, device peak 71,441 MiB, RSS 7.750 GiB |
| `3559` | Rain 501–1,000 | 1 | 99 | Previous result manifest was missing |
| `3560` | Fog 334–666 | 1 | 31 | Same supervisor exception during preflight |
| `3561` | Fog 667–1,000 | 1 | 87 | Previous result manifest was missing |

The host's Python 3.6.8 reproduced the closed-stdout exception when a
subprocess closed its output before exiting. The same CPU check passed with
the upstream supervisor fix. The recovery registrar uses that pinned
supervisor in a run-specific directory. For the first interval of each
chain, the registrar verifies the completed predecessor's saved receipt
because LSF has already pruned those job IDs from its dependency table.
New continuations keep their native LSF dependency and verify the exact
preceding result. When LSF job `3562` released the GPU, the controller
registered rain `3563 → 3565` and fog `3564 → 3566`.
[Pinned supervisor fix](https://github.com/Motoki0705/tennis-lab/commit/84c6ce9d920a45e0290a4069392cd21e7bdebc1a) · [Recovery record](cost-evidence.json)

Rain job `3563` advanced the optimizer and appearance weights for steps
1 and 2 in 7.040 and 4.761 s. Step 3 stopped in the Video-SDS RGB
gradient check, which reports the same exception for missing, zero and
nonfinite gradients. The rain attempt had a sampled device peak of
70,723 MiB and occupied the A100 for 199 s. It ended before the first
25-update checkpoint. The terminal record matched Drive and the pending
dependent `3565` was cancelled before dispatch.

The rain diagnostic `3568` started from seed 42 on the same A100
and replayed the first three attempts on the 1,000-update
schedule with the frozen inputs, 9 frames, resolution 720×480 and batch CFG.
The first two updates sampled the same view and tick pairs as `3563`.
Step 1 loss matched exactly. Step 2 loss was 93,356.859375 in the replay
and 93,386.765625 in `3563`.

The tracing fork checks forward and backward values at existing graph
boundaries. It records the render, VAE input, encoder layers, posterior
and sampled latents, SDS weights and target, loss and scaled loss,
RGB gradient, and moving parameter gradients where reached. Hooks
reduce detached values to scalars. Step 3 used view `frame_000161`, a clip
starting at tick 125, diffusion timestep 444, and loss scale 128. The
rendered RGB, VAE latents, SDS weight (0.8633933551), loss (58,998.8125),
and scaled loss (7,551,848) were finite. The first nonfinite value in the
568 trace entries appeared at the input gradient of the first encoder
3D convolution during backward. Its incoming FP16 gradient was finite
with range [−21,632, 23,648]. Its padded-input gradient, observed as BF16,
contained both negative and positive infinity, which propagated to the
FP32 RGB gradient. The trainer exited before the moving-parameter
backward pass. The trace establishes the convolution boundary and is
consistent with overflow in the scaled backward path.

The diagnostic occupied the A100 for 76 s, with 70,723 MiB peak sampled
device memory. Its first two optimizer updates took 5.042 and 4.623 s.
The Drive result and local SHA-256 matched. CPU loading verified the
2,338,792 B checkpoint at step 2 with optimizer, scheduler, scaler and
RNG state. The LSF wrapper completed the measurement and the trainer
exited with code 1 at step 3.
[Pinned diagnostics fork](https://github.com/Motoki0705/let-it-snow/commit/7aa2d93dd3a463d6c10f44c27c8c858198904b31) ·
[Diagnostic launcher](meiji_rain_diagnose.sh) · [Outcome extraction](summarize_rain_sds.py)

#### Rain continuation with the upstream AMP behavior

The pinned public implementation constructs `GradScaler()`, scales
the backward pass, then calls the scaler's optimizer step and update.
It advances the cosine scheduler on each attempt. CogVideoX guidance
computes and returns the SDS loss and leaves loss scaling to the
caller. PyTorch checks the unscaled optimizer gradients, skips Adam
when they contain Inf or NaN and decreases the scale using its backoff
factor. The early RGB-gradient check that aborted step 3 was added by
the W2 fork.
[Upstream scaler construction](https://github.com/galfiebelman/let-it-snow/blob/dd02634adf2f6d6a847c1861729f6f221876ec34/optimize.py#L380-L382) ·
[Upstream backward and update](https://github.com/galfiebelman/let-it-snow/blob/dd02634adf2f6d6a847c1861729f6f221876ec34/optimize.py#L452-L478) ·
[Upstream Video-SDS](https://github.com/galfiebelman/let-it-snow/blob/dd02634adf2f6d6a847c1861729f6f221876ec34/guidance/cogvideox_guidance.py#L640-L689) ·
[PyTorch 2.9.1 GradScaler](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/amp/grad_scaler.py#L80-L105) ·
[Fork RGB check](https://github.com/Motoki0705/let-it-snow/blob/7aa2d93dd3a463d6c10f44c27c8c858198904b31/guidance/fixed_weather.py#L226-L237)

The continuation reloads the verified step-2 checkpoint and its scale of
128. The fork passes the scaled RGB derivative through the renderer so
GradScaler can check the optimizer gradients. It logs each attempted
step and its scale transition, and records the total skips and their
step indices for each segment. The 1,000-attempt schedule, seed 42,
9 frames, 720×480, batch CFG and input hashes follow the original run.
The segment wrapper saves an atomic local checkpoint after every
attempt and publishes it to Drive every five attempts, at a skip and
at the end of a segment. CPU tests checked that an Inf gradient
preserves the Adam weight and moment, reduces the scale from 128 to 64,
advances the scheduler and permits the next finite optimizer step.
[Pinned continuation fork](https://github.com/Motoki0705/let-it-snow/commit/27c9c974443c3484e38216ca3005349580f34f95) ·
[LSF launcher](meiji_sds_segment.sh) · [Checkpoint publication](meiji_sds_progress.py)

LSF `3570 → 3571 → 3572 → 3573` ends its four segments at attempts
50, 375, 700 and 1,000. Each continuation verifies the preceding
run's status, checkpoint and SHA receipt. The first segment queues
behind the existing A100 allocation `3569`. The pilot projects
1.31–1.32 A100 GPU hours of update computation for the 998 attempts
at the pilot rate. Repeated loads, Drive sync and late training
throughput add uncertainty. The measured skip count, rain calibration
and the 512 assigned rain edits are pending.
[Segment receipts and costs](cost-evidence.json)

#### Completed fog SDS

Fog completed all 1,000 updates. The checksums for steps 666 and 1,000
matched their Drive receipts. The final 51,467,816 B checkpoint was
transferred and verified with the original config, camera and trajectory
pins. The original 333-update allocation in the previous table and the
two continuations used 6,418 s in total.

| Fog allocation | Updates | Mean s/update | Allocated seconds | Torch allocated / reserved peak | Device peak | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `3564` | 334–666 | 6.032 | 2,199 | 51.476 / 72.500 GiB | 74,779 MiB | 7.745 GiB |
| `3566` | 667–1,000 | 5.900 | 2,054 | 51.476 / 73.918 GiB | 76,231 MiB | 9.040 GiB |

The cumulative measured occupancy is 1.36908 GPU hours locally and
2.04167 A100 GPU hours, including pilots and failures.
[Measured rates and calculation](cost-evidence.json)

#### Calibration outputs

`calibration_inputs.py` checks one pinned MPM manifest per frozen
effect and strength, verifies every tick file and applies the W2
composition path to each frozen A0 image with transparent weather.
Use the resulting `settings.json` for the first edited calibration
probe. Its opacity multiplier of 1.0 in each group measures the
unscaled learned opacity before choosing weak and medium multipliers.

Set `W2_PRODUCTION` to the local production directory, `INPUTS` to the
frozen view directory, `W2_PROXY` to the pinned shared PLY and
`W2_CALIBRATION` to a fresh output directory. Use the run-local
Python path below.

```bash
W2_CODE=knowledge/runs/run-court-weather-sun-letitsnow
mapfile -t track_pins < <(jq -er '.turn13_after_restart.calibration_mpm_jobs[]
  | "--track-sha", (.clip_id + "=" + .track_manifest_sha256)' "$W2_CODE/cost-evidence.json")
.venv/bin/python -B "$W2_CODE/calibration_inputs.py" \
  --inputs "$INPUTS" --plan "$W2_PRODUCTION/plan.json" \
  --sds-views "$W2_PRODUCTION/sds-inputs/views.json" --proxy "$W2_PROXY" \
  --tracks "$W2_PRODUCTION/episodes" --output "$W2_CALIBRATION" "${track_pins[@]}"
```

The 32 no-edit JPEGs matched A0 byte for byte. The common geometry
gate found 88 of 88 A0 anchors, zero extra misses and p95 displacement
0.000 px at long edge 512. Preparation took 95.67 s and the geometry
check took 19.35 s on CPU.

The local fog job verified final weights, the fixed training plan and
the original config, track and camera pins. All 16 assigned fog JPEGs and
their transmittance layers matched their checksums. The common geometry
evaluator used those edits and the complementary 16 no-edit controls.
The no-edit structural gate passed on all 32 frozen views. In the fog
edits, 26 of 45 available A0 intersections matched and 19 were missing
(9/22 for weak, 10/23 for medium). Among the matched intersections,
displacement p95 was 0.201 px at long edge 512. The missing intersections
remain visible in the report as failures to match the paint-line template.

Both nominal calibration groups used multiplier 1.0. The table gives the
median across views of median court attenuation `1−T_w`. The number of
views with court pixels in each distance bin is in parentheses.

| Distance | Weak fog | Medium fog |
| --- | ---: | ---: |
| 0–5 m | 0.186 (8) | 0.373 (8) |
| 5–10 m | 0.481 (8) | 0.629 (8) |
| 10–20 m | 0.728 (8) | 0.856 (8) |
| 20 m and farther | 0.850 (3) | 0.965 (7) |

The fog queue reservation lasted 65.057 s. Drawing used 3.512 s
(0.219 s/view) and rollout took 2.355 s over 28 episode ticks with
25,000–40,000 active Gaussians per rendered view. The GPU guard sampled a
0.608 GiB device peak and 2.251 GiB process-tree RSS. Torch allocated
0.141 GiB and reserved 0.188 GiB. The 16 JPEGs occupy 1,247,670 B and the
retained layers 132,334,944 B. These rates describe the assigned early
calibration ticks. The final rain weights and edited rain QA are still
required before the 1,024 training renders.
[Guarded fog entry point](render_fog_calibration.sh) ·
[Fog checkpoint and QA](fog_calibration.py)
[Calibration outputs and hashes](cost-evidence.json)

### Render placement and weather strength

Use the local training queue and its 13 GiB GPU and 8 GiB process RSS
guards for the 32-view QA and subsequent batches. The renderer allocates
the motion prior for each episode's peak particle count and rasterizes
only the particles active at the requested tick. The QA allocation
measures ticks up to 15. Keep the same guards for the later training
ticks and report their own peaks. The renderer uses the moving Gaussian
checkpoint, the shared PLY, local weather tracks and the frozen A0 JPEGs.
The small SDS probe produced
two 332,776-byte checkpoints. For comparison, retaining every native-raster
float32 RGB and transmittance layer for 1,024 edits would take
8,468,905,984 uncompressed bytes. Transfer the finished SDS checkpoints
and verify rendering memory with the production weights and particle count.
[Rendering evidence and byte calculation](cost-evidence.json)

Pass `--strength-scene-root "$B00_SCENE"` to the W2 shard adapter. It
measures transmittance over the projected court-000 footprint while
the rendered layer is available. The sidecar stays with the committed
shard. The distance bands and coverage thresholds match the W1 attenuation
measurement. Rain coverage is the fraction of court pixels attenuated by
at least 2% or 10%. Fog uses the same bands and the attenuation percentiles.
These are rendered optical measurements. Each effect and strength contains
256 views, including any views whose court pixels miss a distance band.
The summary uses equal view weights within each band and reports the number
of contributing views and pixels.

```bash
.venv/bin/python -B knowledge/runs/run-court-weather-sun-letitsnow/weather_strength.py \
  --inputs "$INPUTS" --shards "$W2_RUN/shards" --output "$W2_RUN/weather-strength.json"
```

Use the run-local Python path below for this command and the adapter.
The CPU comparison preserves each frozen edit assignment and the rendered
JPEG hash. Strength calibration uses the held-out QA views. The 1,024-view
summary describes the training edits after the settings are fixed.

#### Training fog images

The passed no-edit gate and final fog checkpoint feed two local MPM
episodes and two dependent render jobs. Weak fog uses the frozen seed
1,981,849,313 and ticks 64–95. Medium uses seed 3,986,959,347 and ticks
96–127. There are 256 assigned views per level at the calibrated
opacity multiplier of 1.0. Each renderer reads the completed MPM job's
manifest SHA and verifies all 500 tick files. It rolls out from tick 0
and uses batches of 64 views for independently verifiable JPEG and
strength receipts. The final fog report checks all 512 file hashes and
uses the same W1 court distance bands and attenuation thresholds. [Render
entry point](render_fog_training.sh) · [Frozen inventory and measurements](fog_training.py)

Both MPM and render jobs finished. The 512 verified JPEGs occupy
16,144,328 B and share their frozen IDs and assignments. The results
and `fog-strength.json` are under
`w2-production/fog-train-20261205T001103Z-6e86/` in the campaign outputs.
The strength report SHA-256 is
`7aaabc30571ef8677adc59c2b0a2159382817ab5d09d52cf9ebe67e96edadf38`.
The W2 publisher still requires all 1,024 edited IDs.

| Stage | Queue wall time | Peak device use | Peak process-tree RSS | Peak active Gaussians |
| --- | ---: | ---: | ---: | ---: |
| Weak MPM, 500 ticks | 263 s | 4.514 GiB | 0.689 GiB | 1,162,357 |
| Medium MPM, 500 ticks | 264 s | 4.514 GiB | 0.691 GiB | 1,162,411 |
| Weak rollout and 256 images | 220 s | 6.124 GiB | 2.319 GiB | 238,911 |
| Medium rollout and 256 images | 214 s | 10.437 GiB | 2.398 GiB | 316,918 |

The rendering processes peaked at 0.425/5.703 GiB allocated/reserved
for weak and 0.541/10.016 GiB for medium. Drawing took 49.276 s and
48.019 s (0.192 and 0.188 s per picture). Rollout took 15.737 s and
22.061 s across the four batches of each episode. Completed registrations
now total about 1.63602 GPU hours locally and 2.04167 GPU hours on A100
before the rain continuation.

| Court distance | Weak fog median attenuation (views) | Medium fog median attenuation (views) |
| --- | ---: | ---: |
| 0–5 m | 0.916278 (237) | 0.916748 (241) |
| 5–10 m | 0.985133 (256) | 0.983683 (256) |
| 10–20 m | 0.999600 (256) | 0.999540 (256) |
| 20 m and farther | 0.999893 (145) | 0.999893 (141) |

At the frozen training ticks the median 0–5 m attenuation is above
0.916 in both nominal groups. The held-out calibration medians were
0.186 and 0.373. The measured training distributions overlap and the
long-distance bands approach full attenuation. This is evidence for
the severity present in the generated JPEGs. Approval is needed to
change the calibration or rendering assignments before using these
images as distinct levels in the comparison.
[Track files, SHA receipts, costs and all distance-band quantiles](cost-evidence.json)

## Run-local CPU tests

Set `I2710_LETITSNOW_SOURCE`, `I2710_LETITSNOW_DIAGNOSTIC_SOURCE`,
`I2710_LETITSNOW_AMP_SOURCE` and `I2710_2DGS_SOURCE` to the pinned
checkouts and run from the repository root.

```bash
export PYTHONPATH=knowledge/runs/run-court-weather-sun-letitsnow:knowledge/runs/run-court-weather-sun-weatheredit:knowledge/runs/run-court-weather-sun-generation:.
export CUDA_VISIBLE_DEVICES=''
.venv/bin/python -B -m pytest -q -n 0 --durations=10 \
  knowledge/runs/run-court-weather-sun-letitsnow \
  knowledge/runs/run-court-weather-sun-generation/test_composite.py \
  tests/unit/synthetic_data_generation/dataset/court/test_metric_scene_boundary.py::test_captured_and_planned_cameras_round_trip_at_nht_boundary \
  tests/unit/synthetic_data_generation/rendering/nht/test_client.py::test_client_uses_file_boundary_and_validates_all_result_arrays
```
