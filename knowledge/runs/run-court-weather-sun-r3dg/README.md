# B00 S2 R3DG sunlight relighting

This run uses the frozen B00 inputs from the [scene and lighting run](../run-court-weather-sun-scene/README.md) for [#2710](https://github.com/Motoki0705/tennis-lab/issues/2710). The official R3DG source and its CUDA extensions live in the external fork.

## Verification design

| Contract | Minimum check |
|---|---|
| Fixed capture split and unchanged K, poses and synthetic IDs | CPU tests use a small off-center camera and tampered file receipt. Reuse the scene run's independent COLMAP reprojection and solar-shadow tests. |
| Explicit GPU renderer boundary | CPU tests verify matching camera/light orders, atomic publication, rejection of missing, corrupt and wrong-shaped linear arrays, and the shared display transform. The tests use no weights and take a few seconds each. |
| Native CUDA and two real shadows | A small GPU fixture checks the real BVH with two directions, two occluders, analytic post shadow location, BRDF gradients, the actual rasterizer, and checkpoint reload. |
| Frozen geometry and same-stage resume | Short GPU trials check geometry hashes across material steps and compare a resumed run against the uninterrupted step sequence. B00 then exercises four captured and four synthetic cameras. |
| Production caster selection, direct-sun comparison and job order | CPU tests exercise all six faces of a rotated, scaled box, the sign and endpoint of an analytical shadow, the eight light assignments and the queue prerequisite check. The CUDA fixture compares the same panel and post before and after restricting casters. |
| Effective real-scene training settings | The CPU test checks the public Tanks and Temples geometry overrides and the existing B00 schedule through the actual options used by the trainer. The short GPU run records the effective options and both sides of each densification. |

## Source and environment

| Component | Upstream commit | Fork / branch / pinned commit | Licence and scope |
|---|---|---|---|
| R3DG | `a102f14c7e34b7bd5e421990e6f1593d39ebab83` | [Motoki0705/Relightable3DGaussian](https://github.com/Motoki0705/Relightable3DGaussian), `tennis-lab-i2710`, `482692609ab88843c725cdf2f5465ae249884be7` | [Inria/MPII Gaussian-Splatting License](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/LICENSE.md), non-commercial research. The changed files and exact pin are also in [vendor.json](vendor.json). |
| BVH | In-tree at the same upstream commit | Synchronized wheel at the build pin in `vendor.json` | [MIT](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/bvh/LICENCE). An explicit wheel supplies the extension. The opacity trace accepts an origin offset and a minimum ray distance. The AABB reduction declares its return type for CUDA 13 CCCL. |
| Rasterizer and KNN | In-tree at the same upstream commit | Wheels at the build pin in `vendor.json` | The root Gaussian-Splatting License and the original Inria notices apply. GLM is bundled with [its own notices](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/r3dg-rasterization/third_party/glm/copying.txt). The Python rasterizer binding requires its built wheel. Its CUDA header includes `<cstdint>` for the fixed-width integer types. |

The fork contains the modified loader, shader and native code. Its headless path uses PyTorch `grid_sample` for learned environment maps, so the unused `nvdiffrast` import is removed from the two environment modules. The EXR decoder comes from PyEXR and FreeImage is absent from initialization. The B00 path imports neither the GUI nor Vis-MVSNet. Torch Scatter is absent from the invoked code. Matplotlib loads only when the optional depth visualizer runs.

The isolated [uv environment](vendor-environment.toml) and [lock](uv-lock.toml) target Python 3.11.15, PyTorch 2.9.1+cu130, torchvision 0.24.1+cu130, CUDA 13.0 and `sm_120`. The build copies the archived TOML lock to uv.lock and runs with GPU visibility disabled. It installs three wheels and records their SHA-256, compiler and package versions, and native `sm_120` ELF entries. The vendor checkout, isolated environment, wheels and extension cache belong in the worktree's ext4 output directory.

```bash
run=knowledge/runs/run-court-weather-sun-r3dg
vendor=outputs/court_detection/campaign/weather-sun-ablation-v1/vendor/r3dg
head=f8bb9c00bb7cafe96cf3b76fa71ad4938be5443f
production_head=482692609ab88843c725cdf2f5465ae249884be7
mkdir -p "$vendor"
git clone https://github.com/Motoki0705/Relightable3DGaussian.git "$vendor/source"
git -C "$vendor/source" switch --detach "$head"
bash "$run/build_vendor.sh" "$vendor"
git -C "$vendor/source" switch --detach "$production_head"
```

The first build produced a KNN wheel, then CUDA 13 CCCL rejected the BVH AABB reduction because its extended device lambda had a deduced return type. The fork declares the existing `aabb_type` result for that lambda. The second build produced the BVH wheel. It exposed a missing `<cstdint>` include in the rasterizer header for `uintptr_t`, `uint32_t` and `uint64_t`. The next build uses the same locked environment and surviving objects.

The rebuilt environment passed all three extension imports and the headless CLI help with GPU visibility disabled. Compiler versions were g++ 13.3.0 and nvcc 13.0.88. The isolated environment used 4.8 GiB and the three wheel archives used 9.1 MiB. The original wheel build used fork commit `d4ac220d4b7fce20d617a5d82c736937e0096a68`. The benchmark wheel hashes are preserved in `benchmark_wheel_build` in [vendor.json](vendor.json). The current wheels were built at synchronization commit `f8bb9c00bb7cafe96cf3b76fa71ad4938be5443f`, with all three imports and native `sm_120` verified. The production fork changes only Python. All three wheel hashes and their native source directories were checked before reusing the build.

| Artifact | SHA-256 | Native CUDA target |
|---|---|---|
| `bvh_tracing` wheel | `771320d5145772018c0e4ed24909489932468df005254152c5bf6e3f6fd24740` | `sm_120` |
| `r3dg_rasterization` wheel | `2836497d8ade6de6435e282b5aab86cdd7f6d457999447c4c62d5f33af55e38f` | `sm_120` |
| `simple_knn` wheel | `1657ff4eb6dc01e10628116ca5ed0959e88a07bec6f3890cad748246c46be857` | `sm_120` |
| `uv.lock` | `104c4eadfd8dcfcf72bd03dc7839b9c11ada555dca0c98ad76552f10b48bf33a` | |

## S2 method

- Geometry uses the same B00 COLMAP text cameras, undistorted 959×539 captures, sparse seed PLY and fixed 429/62 split from #3193. The trainer decodes RGB into a CPU cache and moves one image to the GPU at a time. MVS depth, MVS normals and the object mask are explicitly absent. All pixels enter the color loss. Geometry uses self-rendered depth-normal consistency and the upstream normal-based densification criterion. The projection adapts the rasterizer's half-pixel viewport while keeping the full K in rays and depth backprojection.
- The target schedule is geometry 30,000 steps and material extraction 10,000 steps with 64 fixed FP32 Fibonacci directions per Gaussian. The optimizer and losses come from the fork's R3DG path. The duration and direction count follow paper §5.1. The public Tanks and Temples recipe uses 20,000 additional steps and 32 directions. [Paper §5.1](https://arxiv.org/html/2311.16043#S5.SS1) · [Public TnT recipe](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/script/run_tnt.sh)
- During material fitting, geometry, opacity, normal, RGB SH and the density schedule are frozen. The fit uses the public BRDF and learned local incident SH and global environment. Geometry and material checkpoints save both optimizers where applicable, the camera draw remainder and Python, NumPy and Torch RNGs. A stage transition has its own initialization path. Same-stage resume verifies the settings and frozen tensors.
- Visibility, directions and weights are written sequentially as FP32 memory-mapped arrays. BRDF training transfers a chunk and recomputes its per-ray intermediates for backward. The solar cache keys include frozen tensor SHA-256, exact scene directions in order, direction count and metric ray distances. Revision 3 of the cache identity includes the full-precision caster box and transform in both the 64-direction bake and the sun-disk cache. The trace retains upstream one-sided occlusion and its 0.9 transmittance cutoff. The initial ray offset and minimum hit distance are each 5 mm, expressed in the B00 scene frame through its pinned scale.
- In production, the BVH accepts each Gaussian whose centre lies on or inside all six faces of the frozen weather box in court-000 metres. The approximate bounds are `(-23.408, -18.711, 0.000)` and `(10.140, 18.721, 9.500)`. The shared receiver plan supplies full-precision values. All Gaussians remain receivers and participate in rendering. This limits sunlight shadows to casters inside the box and excludes shadows from buildings outside it. The box predicate depends only on position.
- Rendering uses the shared D65 sky and the prescribed 0.53° disk quadrature. The renderer adds the disk with the same R3DG BRDF and zero learned local incident SH. The no-edit PBR diagnostic retains the learned environment and local SH. Linear RGB includes alpha-premultiplied foreground and the common sky background. JPEG publication applies the common exposure and display transform once. Each successful linear view has a receipt and a digest for retry. The QA directory includes the original SH and PBR reconstructions, sky-only, base color and edited images.

## Smoke and cost measurement

Prepare requests from the read-only sun and foundation output roots. Set `SUN` to the campaign directory containing the scene and lighting receipts, and `INPUTS` to the foundation's frozen inputs directory.

```bash
export PYTHONPATH=knowledge/runs/run-court-weather-sun-r3dg:knowledge/runs/run-court-weather-sun-scene:.
export PYTHONDONTWRITEBYTECODE=1
.venv/bin/python knowledge/runs/run-court-weather-sun-r3dg/prepare_run.py \
  --output "$vendor/requests/fixture.json" fixture
.venv/bin/python knowledge/runs/run-court-weather-sun-r3dg/prepare_run.py \
  --output "$vendor/requests/b00-smoke.json" b00 --scene "$SUN/scene" \
  --lighting "$SUN/lighting" --views "$INPUTS/view-manifest.json" --profile smoke
.venv/bin/python knowledge/runs/run-court-weather-sun-r3dg/prepare_run.py \
  --output "$vendor/requests/b00-full.json" b00 --scene "$SUN/scene" \
  --lighting "$SUN/lighting" --views "$INPUTS/view-manifest.json" --profile full
```

Use absolute request, output and cache paths inside the queue command. The initial stage is `gpu_stage.sh <vendor> <stage> --request <fixture JSON> --output <stage> --cache <cache> fixture`. Submit it to the shared queue with resource `all`. When it passes, use `gpu_stage.sh <vendor> <stage> b00-smoke <B00 smoke JSON>`. The second job runs six geometry steps with a resume at step two, 64-direction visibility, four material steps and four exact synthetic cameras. The parent CLI monitors job completion.

Measure geometry, visibility and material in independent jobs. The geometry benchmark uses the full capture request. Visibility and material reuse the four-capture smoke geometry and split. The fit CLI accepts `fit geometry --stop-after N` and `fit material --stop-after N --initialize-from <geometry checkpoint>`. Subsequent chunks use `--resume <same-stage checkpoint>`. Use `bake --checkpoint <geometry checkpoint>` as the visibility dependency. Smoke material and render stages explicitly allow partial training with `--smoke`. Use `render --qa --checkpoint <material checkpoint>` after the production-length fit and bake for the 32 calibration views. Each command records its phase metrics, and the queue captures wall time. The wrapper limits the trial to fourteen minutes. Store the queue log with peak Torch allocation and reservation, device memory, nvidia-smi samples, host RSS, Gaussian count, time and output bytes.

| Stage | Seconds per step or stage | Peak VRAM | Disk |
|---|---:|---:|---:|
| Analytic fixture attempt 1 | 21.4 s queue wall, stopped before rendering | No nvidia-smi samples | 41 bytes |
| Analytic fixture attempt 2 | 23.19 s stage, 47.07 s queue wall | 26.32/42.00 MiB Torch allocated/reserved, 293 MiB nvidia-smi, 1.248 GiB CUDA device total used | 2,653,847 bytes |
| B00 geometry attempt 1 | 23.51 s geometry stage, 51.71 s queue wall, 0.182 s for update 2 | 566.62/642.00 MiB Torch allocated/reserved, 897 MiB nvidia-smi, 1.838 GiB CUDA device total used | 166,126,199 bytes for step 2 |
| B00 resume through geometry step 6 | 6.021 s stage, 0.144 s/step steady median | 571.83/788.00 MiB Torch allocated/reserved, 2,027.75 MiB CUDA device used | 166,126,007 bytes |
| B00 64-direction bake | 9.383 s stage | 134.72/144.00 MiB Torch, 1,307.75 MiB CUDA device used | 278,281,628 bytes cache |
| B00 material fitting, four steps | 14.187 s stage, 0.687 s/step steady median | 831.15/1,106.00 MiB Torch, 2,337.75 MiB CUDA device used | 207,888,244 bytes |
| B00 four QA views, cold solar caches | 9.587 s stage | 936.08/1,222.00 MiB Torch, 2,451.75 MiB CUDA device used | 132,338,046 bytes linear renders |

The first fixture queue job `0-8203823813468814225_2026-12-02T01-49-46-531185774Z_2238968_i2710-r3dg-fixture-v1.job` ran against tennis-lab `1184e08724c664c527cb13b02dc8344994895df3`. Its queue log records exit 1 during VRAM initialization because the service PATH omitted the WSL driver binary `nvidia-smi`. The 21.4 s charge runs from queue log creation to terminal publication. The retry used the explicit WSL binary directory and finished. Across both jobs S2 occupied 68.48 s (0.0190 GPU hours). See [fixture evidence](fixture-evidence.json) for both job IDs and output hashes.

The 96×74 fixture used 950 Gaussians. A one-metre post under 45° light has an ideal one-metre shadow. The finite-width Gaussian post put the thresholded endpoints at 1.065–1.075 m and reversed their direction with the sun. Both disk samples returned 0 behind each occluder and 1 for the lit probes. The off-centre camera projected to (54.567650, 40.173527) px. Chunked and unchunked BRDF images had zero maximum absolute difference and their gradients matched the fixture tolerance. Material resume matched the uninterrupted step and preserved the frozen geometry hash. The maximum linear RGB increment from the disk was 0.323322. Peak host RSS was 1.946 GiB. The two GPU memory APIs measure different scopes under WSL and both readings are retained.

The first B00 smoke `0-8203810126950336494_2026-12-02T05-37-53-049663505Z_3377304_i2710-r3dg-b00-smoke-v1.job` reached geometry step 2 on 217,407 seed Gaussians. Resume failed because the scheduled `xyz` learning rate was serialized as a NumPy scalar. The fork now stores that value as a Python float. A CPU migration of the pinned local checkpoint changed only this scalar's representation, preserved its numeric value, geometry digest, optimizer tensors and RNG state, and verified strict `weights_only=True` loading. The original SHA-256 is `ca61d5bc8d10919db0c91eb324de8d7c164a4b283542487d5a5aedb8324bdf46` and the recovered SHA-256 is `c625fa12cffc419fcce90b40b4617ee1329498dffae552a19a55a6222b4cc10c`. Pass the recovered checkpoint as the final argument to `b00-smoke` to continue from step 2. Total queue occupancy through this attempt was 120.19 s (0.0334 GPU hours).

The B00 retry resumed through geometry step 6 and ran four material steps on 217,407 Gaussians. The geometry digest stayed identical across the material fit. The fixed request yielded four images at 959×539 with their original camera IDs and light assignments. The CPU publisher verified the raw hashes and produced 20 JPEGs across five diagnostic planes. The retry occupied 58.70 s in the queue, bringing cumulative occupancy to 178.90 s (0.0497 GPU hours). The highest nvidia-smi sample during the retry was 1,470 MiB and maximum host RSS was 2.22 GiB. [B00 smoke evidence](b00-smoke-evidence.json)

The standalone timing runs measure geometry on the complete fixed 429-capture split through step 620, covering the first scheduled densification. They measure a cold 64-direction bake and 64 warm material updates separately at the reused 217,407-Gaussian smoke geometry. The material timing preserves the four-capture smoke split. A fourth timing run measures the same four edit views with the solar caches already present and one edited RGB output per ID. Batch size, FP32, render resolution and the 30,000/10,000-step target schedule stay fixed in these short trials.

## Measured cost before production

The early-density forecast was **3.01 GPU hours** remaining, with a p10–p90 extrapolation of **2.67–3.31 GPU hours**. A sensitivity calculation at the first densified count gave 3.28–4.01 hours. The combined planning range was **2.67–4.01 GPU hours**. It exceeded the allocation in effect at the time. The December 4 decision removed the GPU-hour cap and retained the per-job resource limits. [Campaign agreement](https://github.com/Motoki0705/tennis-lab/issues/3179#issuecomment-7411562936)

| Standalone stage | Input | Measured runtime | Peak Torch allocated / reserved | Peak CUDA device used / nvidia-smi | Output |
|---|---|---:|---:|---:|---:|
| Geometry | 429 captures, 620 steps, 217,407→289,583 Gaussians | 0.1257 s/step median, 0.1047 s CUDA event median, 93.69 s queue | 806.81 / 1,000.00 MiB | 2,151.75 / 1,167 MiB | 774,831,610 bytes |
| Cold 64-direction bake | Smoke geometry, 217,407 Gaussians | 8.63 s stage, 14.68 s queue | 134.72 / 144.00 MiB | 1,307.75 / 323 MiB | 278,281,628 bytes cache |
| Material resume | Four captures, 64 updates, 217,407 Gaussians | 0.6794 s/step median, 0.6749 s CUDA event median, 55.61 s queue | 834.90 / 1,100.00 MiB | 2,331.75 / 1,351 MiB | 207,888,612 bytes |
| Warm edited render | Four fixed cameras and cached disk directions | 0.1957 s/view median, 0.1769 s CUDA event median, 8.66 s queue | 634.30 / 882.00 MiB | 2,111.75 / 1,127 MiB | 24,817,629 bytes |

Total queue occupancy through these jobs, including both failed launches, was 351.53 s or 0.09765 GPU hours. The peak host RSS across the timings was 2.53 GiB. Warm edited rendering reproduced all four B00 linear images exactly with the original caches. The early geometry run covered all 429 captures and the first densification at step 600. Full-fit throughput and peak VRAM remain unmeasured. [Phase timings, queue IDs, artifact digests and forecast formula](cost-evidence.json)

The forecast multiplies steady p10/p50/p90 times by 30,000 geometry steps, 10,000 material steps and 1,024 warm edits. It adds one cold 64-ray bake and 32 cold diagnostic views covering all 12 sun angle pairs. The sensitivity estimate scales the per-Gaussian stages by 289,583/217,407. The limits are scenarios based on early geometry and four-view material and render timings. Late densification may move the actual cost and memory outside this range.

Two cold bakes with the same geometry and recipe matched the 64 directions and weights byte for byte. The visibility arrays differed in 13,808 of 13,914,048 ray values, including 3,918 zero/nonzero changes. Warm-cache rendering reused the original values and matched exactly. The affected timings used fork `6e0ea156eb206065c9b8885d254c53ab7062f84f`. The rebuilt BVH correction adds release/acquire ordering when publishing child bounds, versions the cache key and prevents rendering a checkpoint with a different cache schema. Retain the old checkpoint and exact cache together for reproducibility. Two independent follow-up jobs used the same geometry-step-6 checkpoint in fresh cache directories. Both produced identical manifests, directions, weights and **13,914,048 visibility values**, matching the original visibility values used for the material timing. The synchronized build also passed the 950-Gaussian fixture again, including both blocker probes, 1.065–1.075 m post shadows, BRDF gradients and same-stage restore. B00 resumed from step 2, finished geometry step 6 and four material updates, and published 20 diagnostic JPEGs across four fixed views. Its maximum CUDA device usage was 2,451.75 MiB and the spot-check material median was 0.740 s/step. These four verification jobs occupied 102.22 s. Including all launch attempts, S2 occupied **453.75 s (0.12604 GPU hours)**. [Synchronized build verification](bvh-validation.json)

```bash
.venv/bin/python knowledge/runs/run-court-weather-sun-r3dg/publish_qa.py \
  --request "$vendor/requests/b00-smoke.json" --rendered "$vendor/b00-smoke-v3/rendered" \
  --output "$vendor/b00-smoke-v3/qa"
.venv/bin/python -m pytest -n 0 -q --no-cov --durations=0 \
  knowledge/runs/run-court-weather-sun-r3dg \
  tests/unit/synthetic_data_generation/test_scene_contract.py::test_scene_camera_strict_json_round_trip_and_projection \
  knowledge/runs/run-court-weather-sun-scene/test_lighting.py::test_metre_post_shadow_length_and_reversal
```

The local CPU check passed eight tests in 4.35 s, including four new bridge tests. The slowest new call took 0.02 s. In a temporary copy, replacing the recipe's exposure with 1.0 caused the JPEG-bytes assertion to fail. The original check passed. Both B00 requests were generated from the actual pinned inputs and matched the expected 4/4 and 429/32 capture/render counts.

## B00 production and direct-sun gate

The production request uses the frozen S1 `receiver-plan-with-posts.json`. Its exact SHA-256 and the receiver, view and capture identities are checked in `prepare_run.py`. The plan was produced by `shadow_receivers.py` in the [S1 run](../run-court-weather-sun-gsir/README.md). The WeatherEdit `scene_geometry()` calculation produced exactly the same box and transform. Running the two fork predicates on the 217,407 B00 COLMAP seed centres yielded 81,557 casters and zero disagreements. The production request matched all eight B00 base IDs and light IDs from the S1 post probe in the same order. [CPU preflight evidence](caster-preflight.json)

The launch below reproduces the first December 4 attempt from tennis-lab `1bde5f43e31474221329076ddca6056b43b9e565` and fork `07f4f816c8f3c3261c7d50de200c75002270771b`. Check out those commits to reproduce the archived command and its v1 sunlight test. The current launcher is documented below.

Set `RECEIVERS` to the pinned S1 receiver plan and `QUEUE` to the shared training queue directory. `SESSION` is the worker's queue session ID. Use the `SUN`, `INPUTS`, `run` and `vendor` paths above.

```bash
export PYTHONPATH=knowledge/runs/run-court-weather-sun-r3dg:knowledge/runs/run-court-weather-sun-scene:.
export PYTHONDONTWRITEBYTECODE=1
.venv/bin/python knowledge/runs/run-court-weather-sun-r3dg/prepare_run.py \
  --output "$vendor/requests/b00-production-v1.json" b00 --profile production \
  --scene "$SUN/scene" --lighting "$SUN/lighting" --views "$INPUTS/view-manifest.json" \
  --receivers "$RECEIVERS"
.venv/bin/python knowledge/runs/run-court-weather-sun-r3dg/production_jobs.py \
  --vendor "$vendor" --root "$vendor/b00-production-v1" \
  --request "$vendor/requests/b00-production-v1.json" \
  --fixture-request "$vendor/requests/fixture.json" \
  --bootstrap "$vendor/b00-bench-geometry/geometry-000620.pt" \
  --queue-dir "$QUEUE" --session "$SESSION" --submit
```

Without the submit flag, the launcher checks the bootstrap SHA-256, loads the checkpoint on CPU and compares its capture split, optimizer schedule and seed to the production request. It prints the job plan. In the queue the analytic fixture is followed by geometry segments of up to 3,000 updates through step 30,000, one 64-direction bake, 500-update material segments through step 10,000 and the direct-sun probe. Geometry resumes at step 620 of the full-capture timing run. Fit checkpoints include optimizer and RNG state and are written every 500 geometry or 250 material steps and at each segment end. Each job requires the preceding completion metrics. The launch checks the request hash and uses the entire GPU slot, a 56-minute command limit, a 10 GiB systemd memory limit, an 8 GiB peak RSS guard and the 13 GiB total GPU guard. Registration IDs are written under the production root. Queue occupancy, phase time, peak memory, file size, checkpoint SHA-256 and the four bake-file digests are retained there.

The probe uses the same 45° and 75° conditions at azimuths 0°, 90°, 180° and 270° as S1. It requires solar disk visibility p50 ≥ 0.9 independently in each condition, on the court plane with the outer metre and the projected net-shadow band omitted. Each disk ray uses the common solid-angle weight and R3DG's 5 mm trace offset and near distance. The net midpoint and both posts at azimuths 90° and 270° must cast a sub-0.5 segment toward the predicted side, with both endpoints within the measured alignment q95 (0.188 m) of the analytic segment. Both posts are tested at the nominal X and at the S1 offsets within that uncertainty. The probe records all nine profiles per light, including the two azimuths parallel to the net. On failure it records in-box caster height, position, opacity and scale distributions and re-traces a fixed subset of blocked floor probes against each height stratum. The height groups are used for diagnosis.

The production renderer requires the passing direct-sun receipt for the exact material checkpoint and receiver plan. The next step after a pass is the formal 32-view QA against A0 on the shared frozen court anchors. The 1,024 edits require that QA to pass as well.

### December 4 production attempt

The CUDA fixture passed with 950 receivers and 569 in-box casters. Both solar directions gave visibility 1 for both sun samples at the excluded panel and 0 for both samples in the in-box post shadow. Post endpoints were 1.065–1.075 m. The fixture took 19.46 s within its 31.78 s queue allocation. Its sampled CUDA device peak was 1.25 GiB and peak host RSS was 2.08 GiB.

The first B00 geometry segment resumed at step 621 and completed update 1,799. At update 1,800, the normal-gradient condition selected 381,364 candidates among the 3,435,231 Gaussians present after cloning and before splitting. CUDA failed to allocate a 680.00 MiB buffer while appending rows to Adam's second moment. PyTorch reported 6.91 GiB allocated, 3.09 GiB reserved and unused, and a 10.65 GiB allocator limit. CUDA reported 4.70 GiB free out of 15.90 GiB, or about 11.20 GiB used at the failure. The five-second nvidia-smi sampler recorded a maximum of 10,412 MiB. The stage emitted no terminal timing or peak RSS receipt. The launcher already set `PYTORCH_ALLOC_CONF=expandable_segments:True`.

| Geometry point | Gaussians | Evidence |
|---|---:|---|
| 620 | 289,583 | Full-capture benchmark checkpoint reused for production |
| 1,000 | 979,105 | Saved after pruning, 748,075,063 bytes |
| 1,500 | 2,607,482 | Latest saved checkpoint after pruning, 1,992,154,103 bytes |
| 1,800 | 3,435,231 | After cloning and before the failed split |

The two production checkpoints loaded in PyTorch 2.9.1+cu130 on CPU with `weights_only=True` and verified frozen geometry digests, the fixed 429-capture split, seed, optimizer tensor shapes and presence of the RNG state. The latest checkpoint SHA-256 is `74efabef7df8d6a59d7692c57948abbd9bfd22e7e523ced82e007e50bcb0690b`. It preserves the state for a restart at update 1,501.

From steps 1,300 to 1,800, the pre-split count increased by about 355,437 Gaussians per 100 steps. A linear continuation of this rate and the measured memory increase from step 620 to the failure window puts the 13 GiB limit at about step 1,975–2,078, with 22.4–23.5 GiB at step 3,000. The two projections use nvidia-smi and CUDA device-memory readings. They describe early growth in the current implementation. The first opacity reset is at step 3,000, and the configured density changes stop before step 10,000. The resource requirement for 30,000 geometry updates and the remaining GPU hours are undetermined. The seed-density estimate above predates this growth.

The geometry attempt occupied 156.91 s in the queue. All 31 dependent jobs, including the direct-sun job, exited at the missing-prerequisite check before starting the stage process. They held the queue for another 12.30 s. Cumulative S2 queue occupancy is **654.74 s (0.182 GPU hours)** including previous trials and these short exits. The B00 visibility bake, material fitting, direct-sun measurement, 32-view QA and training edits are pending. Resume requires a memory-compatible plan for the fixed experiment. [Terminal receipts, measurements and artifact SHA-256](production-evidence.json)

## Why B00 density grew

The three fits shared the exact 217,407-point PLY and 429 training rasters at **959 × 539**. The W2 input filters the common COLMAP camera table to the 429 training rows and uses `resolution=1`. S1 and S2 read the equivalent subset in the common 491-camera export. CPU verification matched all 429 world-to-camera transforms and image bytes. No additional scene transform enters the three fits. The checkpoint radii below agree to within 0.0000003 NHT scene units, about 24.16 m on all three paths. The seed PLY stores zero normal vectors. R3DG's stock `fetchPly` seeds random normals for this case and its loader uses RNG seed 42. W2's static fit uses RNG seed 0 with the same PLY. [Input and checkpoint hashes](densification-input-audit.json) · [R3DG seed-normal loader](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/scene/dataset_readers.py#L128-L143)

| Effective training setting | S2 at the failed fit | S1 GS-IR | W2 static 3DGS |
|---|---|---|---|
| Seed points and training image size | 217,407 at 959 × 539 | Same | Same |
| `cameras_extent` in scene units | 1.687435627 | 1.687435866 | 1.687435579 |
| Extent calculation | 1.1 × maximum distance of the train-camera centres from their mean, using FP32 world-to-camera matrices in `getNerfppNorm` | Same formula from FP64 centres | Same formula through the COLMAP loader's `getNerfppNorm` |
| `percent_dense` and split radius cutoff | 0.001 × extent, about 0.0242 m | 0.01 × extent, about 0.2416 m | 0.01 × extent, about 0.2416 m |
| Image-plane gradient threshold | 0.0002 | 0.0002 | 0.0002 |
| Densification start, interval, exclusive end | 500, 100, 10,000. First event at 600 | 500, 100, 15,000. First event at 600 | 2,000, 100, 15,000. First event at 2,100 |
| Opacity reset | Every 3,000 updates while densification is active | Same | Same |
| Prune at density events | Opacity <0.005 or accumulated weight <0.0001. After update 3,000 the size test also uses screen radius >20 or max scale >0.1 × extent | Opacity <0.005. Same size thresholds after 3,000 | Opacity <0.005. Same size thresholds after 3,000 |
| Clone and split candidates | Averaged screen-space gradient ≥0.0002 **or** averaged normal-gradient norm ≥2e-9. At or below the cutoff a candidate is cloned, above it the parent is replaced with two samples. Normal selection is active at the first event | Screen-space gradient only, with the same two-way split above cutoff | Screen-space gradient only, with the same two-way split above cutoff |

The S2 settings were read from `geometry-001500.pt`. The S1 checkpoint contract supplies the full-resolution geometry request, and the benchmark receipt identifies the fork that supplies its optimizer defaults. W2 stores its static fit arguments with the 5,000-step checkpoint. The S1 and W2 opacity reset and size-based pruning guards are in their fitting loops. [R3DG options](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/arguments/__init__.py#L98-L122) · [R3DG split, clone, prune and gradient accumulation](https://github.com/Motoki0705/Relightable3DGaussian/blob/07f4f816c8f3c3261c7d50de200c75002270771b/scene/gaussian_model.py#L789-L920) · [S1 fit settings](https://github.com/Motoki0705/GS-IR/blob/0a265ef341e47b842b63c5fb47c31d17729e2844/arguments/__init__.py#L80-L97) · [S1 pruning](https://github.com/Motoki0705/GS-IR/blob/0a265ef341e47b842b63c5fb47c31d17729e2844/scene/gaussian_model.py#L691-L723) · [W2 static settings](https://github.com/Motoki0705/let-it-snow/blob/ecc27a60cd724fd6f38284cbfd9483dcd72ab5c0/arguments/__init__.py#L72-L90) · [W2 static fit loop](https://github.com/Motoki0705/let-it-snow/blob/ecc27a60cd724fd6f38284cbfd9483dcd72ab5c0/train.py#L192-L202) · [W2 pruning](https://github.com/Motoki0705/let-it-snow/blob/ecc27a60cd724fd6f38284cbfd9483dcd72ab5c0/scene/gaussian_model.py#L711-L745)

| Update | S2 count | S1 count after the event | W2 static count |
|---:|---:|---:|---:|
| 0 | 217,407 | 217,407 | 217,407 |
| 500 | 217,407 | 217,407 | 217,407 |
| 600 | 289,583 | 215,670 | 217,407 |
| 700 | 290,879 before split | 214,289 | 217,407 |
| 900 | 549,527 before split | 209,340 | 217,407 |
| 1,000 | 979,105 | 207,073 | 217,407 |
| 1,300 | 1,658,047 before split | 203,089 | 217,407 |
| 1,500 | 2,607,482 | 202,283 | 217,407 |
| 1,700 | 3,058,811 before split | 202,387 | 217,407 |
| 1,800 | 3,435,231 before the split that ran out of memory | 204,512 | 217,407 |
| 2,000 | Unreached | 206,501 | 217,407 |
| 5,000 | Unreached | | 265,438 |
| 30,000 | Unreached | 1,288,835 | |

Unlabeled S2 counts from update 600 onward are saved after pruning. S2's intermediate values come from the CUDA log after cloning, before splitting and final pruning. W2's constant count through update 2,000 follows from the checkpoint settings and the static loop's first mutation at 2,100. R3DG's additional candidate path and smaller split cutoff explain how it can grow faster with the same positions and scale. The old run reported 381,364 above-threshold normal candidates at update 1,800 before checking split size. The count includes potential overlap with the screen-space criterion, so it does not measure the number of splits attributable solely to normals. [S2 log measurements](production-evidence.json) · [S1 early counts and W2 checkpoint](densification-input-audit.json) · [S1 30,000-update record](../run-court-weather-sun-gsir/production-evidence.json)

### Public real-scene settings check

The failed fit used the upstream global default `2e-9`, which also appears in paper §5.1, and left depth variance at 0. The official real-scene Tanks and Temples command sets normal-gradient threshold `1e-8` and depth variance `0.02`. It retains the same 0.001 density fraction, 0.0002 screen-gradient threshold and density schedule. The paper reports 30,000 geometry steps, 10,000 material steps and 64 incident directions. The Tanks and Temples script resumes its material stage from step 30,000 and targets step 50,000 with 32 directions. B00 uses the paper's material schedule. [Paper §§3.2 and 5.1](https://arxiv.org/html/2311.16043v2#S5.SS1) · [Public Tanks and Temples recipe](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/script/run_tnt.sh#L7-L39)

The B00 adapter now applies both real-scene geometry overrides. Tanks and Temples also uses an object-mask entropy loss. B00 retains the approved mask-free objective and the frozen NHT-scale inputs. The original R3DG loader and split, clone and prune operations supply the same initialization and density rules.

The qualification starts from step 0 with the 30,000-step learning-rate schedule and stops at 3,000. Adam and geometry checkpoints are saved every 500 updates. The 14-minute queue command records the effective settings, counts and CUDA device-memory samples before and after each density event, cumulative Torch allocated and reserved peaks, five-second nvidia-smi samples and the terminal checkpoint hash. Use the existing frozen production request and a fresh output directory. The short run determines whether the full schedule can be attempted within 13 GiB. The previous checkpoint and its forecast describe the older geometry objective.

```bash
vendor=$(realpath "$vendor")
stage="$vendor/b00-tnt-geometry-3000-v1"
args=(systemd-run --user --scope -p MemoryMax=10G -- bash "$run/gpu_stage.sh"
  "$vendor" "$stage" --request "$vendor/requests/b00-production-v1.json"
  --output "$stage" --cache "$stage/cache" fit geometry
  --stop-after 3000 --save-every 500 --expected-start-step 0)
printf -v queue_command '%q ' "${args[@]}"
TRAINING_QUEUE_DIR="$QUEUE" bash .agents/skills/training-queue/scripts/training_queue.sh \
  add "$queue_command" --name i2710-r3dg-b00-tnt-geometry-3000-v1 \
  --provider codex --session "$SESSION" --issue 2710 --resource all \
  --idempotency-key i2710/r3dg/b00-tnt-geometry-3000-v1
```

### Corrected B00 run through step 3,000

The corrected run completed 3,000 updates at tennis-lab `e8fc070d3d066cf41db53b083ceee853faada477` and fork `482692609ab88843c725cdf2f5465ae249884be7`. The effective settings receipt confirmed a `1e-8` normal-gradient threshold and a `0.02` depth-variance weight on the full 429-capture roster, with a scene radius of 1.687435627 NHT units. At step 1,500 it had 609,056 Gaussians, 76.6% fewer than the old recipe at the same step. This measures the combined effect of the two overrides. [Queue receipt, settings, density trace and artifact hashes](tnt-geometry-evidence.json)

| Update | Corrected Gaussian count |
|---:|---:|
| 0 and 500 | 217,407 |
| 1,000 | 344,206 |
| 1,500 | 609,056 |
| 2,000 | 820,615 |
| 2,500 | 958,604 |
| 3,000 | 1,048,354 |

The geometry stage took 267.82 s and occupied the queue for 324.64 s. The last 500 steps took a median 0.0635 s per update (p10–p90 0.0585–0.0711 s). Peaks were 2.61 GiB Torch allocated, 3.35 GiB Torch reserved, 4.23 GiB total CUDA device memory sampled inside the process, 3,330 MiB in the five-second nvidia-smi samples, and 2.56 GiB host RSS. The method has occupied the shared queue for 979.38 s (0.2721 GPU hours) including the failed production attempt, the corrected probe and earlier trials. The geometry metrics counted 3,054,908,115 output bytes before publishing the final metrics receipt.

The six checkpoints loaded on CPU with `weights_only=True`. Their optimizer moment shapes, geometry SHA-256 digests, settings and the deterministic 3,000-step capture order matched the recorded job. The last checkpoint is 800,980,151 bytes with SHA-256 `c27a70f5a048062bc0d139c6c22140e484bb446414936281e266354a831360bc`. It includes the step-3,000 opacity reset and preserves the RNG and optimizer state for a resume at step 3,001. The weather-box predicate selected 916,469 of its 1,048,354 centres. This is a caster count before a visibility bake.

### Production resource projection

The full geometry schedule can change density through step 9,900. The scenarios below extend three measured net growth rates to that step and hold the count constant to step 30,000. The probe ended at the first opacity reset. Subsequent density events also apply the size-pruning rule, so the realized count can fall outside these scenarios.

| Growth window | Gaussians per 100 updates | Projected final count | Geometry peak (GiB) | 64-ray bake peak (GiB) | Material peak (GiB) | Warm render peak (GiB) | Projected remaining stage time (GPU h) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2,500–3,000 | 17,950 | 2.29M | 7.89 | 2.71 | 13.23 | 10.97 | 20.2–23.0 |
| 2,000–3,000 | 22,774 | 2.62M | 8.88 | 2.94 | 14.99 | 12.40 | 23.2–26.3 |
| 1,000–2,000 | 47,641 | 4.34M | 13.96 | 4.13 | 24.07 | 19.78 | 38.3–43.5 |

The geometry figures use the change in sampled device peak from updates 1,500 to 3,000, or 2.96 GiB per million additional Gaussians. The bake, material and warm render figures hold the observed 1.13 GiB CUDA baseline fixed and scale the remaining memory from the 217,407-point benchmarks by the point-count ratio. The full-density allocator and rasterizer peaks remain unmeasured after the four-capture material benchmark. The 64-direction bake streams 8,192 Gaussians at a time and would write 2.93–5.55 GB to disk for direction, area and visibility arrays. BVH build and tracing costs also depend on the final caster count. The probe's CUDA samples can miss transient allocations.

The GPU-hour figures scale the last-500 geometry p10 and p90 by the projected live point count per update. They similarly scale the seed-density bake, material p10/p90 and warm render p10/p90 for 1,024 edits. These scenarios omit cold solar caches, direct-sun and 32-view QA, checkpoint I/O and queue overhead. Material dominates at roughly 6.7–14.5 s per update across the scenarios. The previous 500-update material segments could exceed the per-job time allowance at this density. A production split requires a fresh timing measurement and shorter resumable segments if the measured throughput calls for them. [Seed-density benchmarks](cost-evidence.json) · [Projection inputs and calculations](tnt-geometry-evidence.json)

The 2,000–3,000 growth rate projects 14.99 GiB during material fitting, and the earlier rate projects 13.96 GiB during geometry. The follow-up authorizes local geometry with the existing guard and places material fitting and rendering on the meiji-ia A100 80 GB after the direct-sun decision.

## Production geometry and direct-sun v2

The current launcher verifies the corrected step-3,000 checkpoint and the frozen B00 request on CPU. It plans nine 3,000-update geometry segments, the 64-direction hemisphere bake, and the eight-light direct-sun trace. Each stage requires its predecessor's terminal metrics. Geometry saves every 500 updates. All eleven jobs use `resource=all`, the 56-minute command limit, the existing 13 GiB GPU and 8 GiB RSS guards, and the 10 GiB systemd scope. A failed segment preserves its last checkpoint and blocks downstream stages. The terminal trace publishes the per-receiver measurements, per-Gaussian contributions and net and post profiles for CPU classification.

```bash
stage="$vendor/b00-production-tnt-v2"
.venv/bin/python knowledge/runs/run-court-weather-sun-r3dg/production_jobs.py \
  --vendor "$vendor" --root "$stage" --request "$vendor/requests/b00-production-v1.json" \
  --bootstrap "$vendor/b00-tnt-geometry-3000-v1/geometry-003000.pt" \
  --queue-dir "$QUEUE" --session "$SESSION" --submit
.venv/bin/python knowledge/runs/run-court-weather-sun-r3dg/qualify_direct_sun.py \
  --request "$vendor/requests/b00-production-v1.json" --trace-dir "$stage/direct-sun-v2" \
  --checkpoint "$stage/geometry-030000/geometry-030000.pt" --output "$stage/direct-sun-v2/direct-sun.json"
.venv/bin/python knowledge/runs/run-court-weather-sun-r3dg/analyze_first_hits.py \
  --request "$vendor/requests/b00-production-v1.json" --trace-dir "$stage/direct-sun-v2" \
  --checkpoint "$stage/geometry-030000/geometry-030000.pt" --output "$stage/direct-sun-v2/first-hit-analysis.json"
```

These commands use separate pinned fork checkouts. Geometry and hemisphere baking use `482692609ab88843c725cdf2f5465ae249884be7`. The sunlight trace uses `d6d5c46f103a6e20f760afc10d484fb4109ded76` in `direct-sun-v2/source` and the two native wheels built from `784baa74f348c130d2d2d492afb3f3d0db9f9833`. Build them with [build_direct_sun.sh](build_direct_sun.sh) from the verified native source. The diagnostic site directory carries independent wheel and binary SHA-256 pins. Local imports and native sm_120 ELF verification passed with the existing CUDA 13.0 and Torch 2.9.1+cu130 environment. The queued trace starts with fixed CUDA fixtures for the nearest contributing hit and pixel weight before processing B00. [Source and binary pins](vendor.json)

The trace keeps the aligned floor ROI, 16-sample solar disk, weather box, and 5 mm ray offset and near distance. For each floor point with disk-averaged visibility below 0.5, it records the nearest contributing Gaussian on the centre ray. The diagnostic traversal finds the first hit by distance and preserves the original visibility computation. An unassigned dark point is recorded separately and prevents a passing receipt until the attribution is resolved. For each implicated Gaussian, the scan records the maximum pixel weight `alpha × transmittance` over the same 429 capture cameras and the index of the capture that supplied it. This diagnostics-only output uses the same accumulation convention as the S1 observation. [S1 capture contribution](../run-court-weather-sun-gsir/README.md#最近傍カメラと撮影画像への寄与)

The v2 rule counts real blockers at or above 5 m, more than 0.5 m horizontally outside the playable rectangle, or within 0.3 m of the net or posts. Other attributed blockers count as false. The aligned floor uncertainty splits false blockers into near-floor and elevated components for diagnosis. Height and captured-view evidence alone do not identify elevated components as people. Each light requires no more than 5% of its floor ROI to be falsely blocked. Both post profiles must pass for the four nonparallel light cases. The trace also retains net midpoint checks and the area attributed to real blockers. The weather box clips the +X crown at 10.14 m and the top at 9.5 m.

### Completed geometry and bake

All eleven local jobs completed at tennis-lab `3213024975978337c7960539a1d5ff19a3ff4b03`. CPU verification checked the nine terminal checkpoints, their input SHA-256 chain, all 27,000 resumed camera draws, fixed geometry hashes, the final PLY, the four hemisphere cache files and the direct-sun receipts. The final geometry contains 513,473 Gaussians and its checkpoint SHA-256 is `8d56394da5cabfbbce0ab50f593b741c48f22ffbb248f2184f9ac6bf88c400a5`. The largest count observed at a density event was 1,110,105. Pruning after the later opacity resets reduced the count to 826,112 at update 6,100 and 523,268 at update 9,100. The count stabilized at 513,473 after the final density event at update 9,900. [Terminal receipts, density and file hashes](production-v2-evidence.json)

| Completed stage | Gaussians | Stage time (s) | Queue occupancy (s) | Peak sampled device VRAM (GiB) |
|---|---:|---:|---:|---:|
| Geometry 6,000 | 1,048,445 | 335.35 | 353.21 | 4.02 |
| Geometry 9,000 | 692,515 | 240.68 | 262.61 | 3.57 |
| Geometry 12,000 | 513,473 | 206.00 | 223.41 | 3.84 |
| Geometry 15,000 | 513,473 | 190.34 | 208.56 | 4.42 |
| Geometry 18,000 | 513,473 | 167.33 | 180.13 | 4.26 |
| Geometry 21,000 | 513,473 | 159.12 | 166.77 | 4.59 |
| Geometry 24,000 | 513,473 | 169.43 | 179.76 | 4.81 |
| Geometry 27,000 | 513,473 | 162.40 | 172.89 | 4.38 |
| Geometry 30,000 | 513,473 | 168.56 | 177.77 | 4.24 |
| 64-direction bake | 513,473 | 13.19 | 20.78 | 1.52 |
| Eight-light trace and captured-view scan | 513,473 | 16.57 | 23.09 | 4.83 |

The nine geometry stage medians ranged from 0.0425 to 0.0736 s/update. Their recorded outputs totalled 25.03 GB, including 54 checkpoints and the final PLY. The hemisphere cache used 657,246,810 bytes and 451,503 in-box casters. Its 32,862,272 ray samples included 30,589,428 with zero visibility (93.08%). This batch occupied the local GPU queue for 1,968.99 s (0.5469 GPU hours), bringing cumulative S2 occupancy to **2,948.37 s (0.8190 GPU hours)**. The batch peaks were 2.63 GiB Torch allocated, 3.63 GiB reserved, 3,944 MiB sampled by nvidia-smi, and 4.04 GiB host RSS.

### Direct-sun v2 result

**All eight conditions failed.** Floor visibility had a median of zero in each condition. Every blocked point had a recorded centre-ray hit. Near-floor and elevated blockers together account for 95.38%–97.65% of the floor ROI, with a 5% allowance. Both post profiles were fully blocked across the test interval in all four perpendicular light cases. Their intervals extended 0.60 m beyond both ends of the expected 1.07 m or 0.287 m shadow, exceeding the 0.188 m tolerance. The native fixture found the nearer of the two eligible hits and returned bit-identical RGB in both raster weight modes. [Raw artifact hashes, post profiles and GPU fixture result](production-v2-evidence.json)

| Azimuth / elevation | Floor ROI points | Blocked points | Near-floor false | Elevated false | Total false | Assigned real | Post gate |
|---|---:|---:|---:|---:|---:|---:|---|
| 0° / 45° | 156,672 | 156,504 | 19,575 | 130,116 | 95.54% | 4.35% | — |
| 0° / 75° | 156,672 | 156,651 | 33,976 | 116,351 | 95.95% | 4.04% | — |
| 90° / 45° | 140,800 | 140,800 | 19,535 | 117,955 | 97.65% | 2.35% | Failed |
| 90° / 75° | 152,064 | 152,064 | 36,649 | 111,298 | 97.29% | 2.71% | Failed |
| 180° / 45° | 156,672 | 156,672 | 25,472 | 124,738 | 95.88% | 4.12% | — |
| 180° / 75° | 156,672 | 156,672 | 39,600 | 109,839 | 95.38% | 4.62% | — |
| 270° / 45° | 140,800 | 140,800 | 24,710 | 110,918 | 96.33% | 3.67% | Failed |
| 270° / 75° | 152,064 | 152,064 | 40,117 | 107,113 | 96.82% | 3.18% | Failed |

Near-floor hits account for 12.49%–26.38% of each ROI. Their 1,037 unique Gaussian centres have median height 0.094 m. Elevated hits account for 70.11%–83.77% of each ROI. Their 8,019 unique centres have median height 0.930 m and median maximum scale 0.373 m. The largest recorded pixel contribution across the 429 captures is positive for 921 near-floor and 7,596 elevated Gaussians. Among the 595 Gaussians assigned to real-blocker groups, 572 have positive capture contribution. These statistics establish where the recorded Gaussian centres and ray contributions occur. Attribution to individual people in the source captures remains unresolved.

The CPU analysis reconstructed each attributed Gaussian's peak along its centre ray. Even for elevated centres, the median peak was only 0.030–0.044 m from the shifted ray origin across the eight conditions. The individual alpha at that peak exceeded 0.1 for 7.46%–9.21% of elevated hits and 23.69%–30.66% of near-floor hits. First-hit labels describe the nearest contributing Gaussian. The disk visibility used by the gate reflects all contributions up to the native cutoff. The gate outcome therefore leaves the separate cumulative effects of surface overlap and higher floaters unresolved. [First-hit calculation and contribution breakdown](production-v2-evidence.json)

The failed gate paused production before material fitting, 32-view formal QA and the 1,024 training edits. Scaling the early local timings by the measured final count gives 4.33–4.92 GPU hours for the remaining warm material and render stages as a reference. Cold solar caches, QA and I/O add costs, and A100 throughput remains unmeasured.

### Comparison with the upstream receiver path

| Operation | Upstream R3DG relighting | Initial B00 direct-sun v2 probe |
|---|---|---|
| Receiver and directions | `relighting.py` calls `update_visibility`. It sends deterministic hemisphere directions from each Gaussian's centre, oriented by its normal. The renderer samples the new HDR environment on those directions. | The S1 floor and post-profile points on the aligned plane receive 16 directions prescribed by the shared solar-disk recipe. |
| Ray offset and near distance | `RayTracer.trace_visibility` adds `0.05 × direction` in scene units. The CUDA opacity tracer tests `t < 0.01` from that shifted origin. Both constants are in scene units. | The request uses 0.005 m for both ray distances. The parameterized CUDA fork uses `t <= min_distance`. |
| BVH attenuation | The tracer ignores caster opacities below `1/255` and back-facing casters. It multiplies the remaining `1 − alpha` factors and returns zero when cumulative transmittance falls below 0.9. | The same attenuation and early-out are used with casters selected by the shared court weather box. A separate diagnostic records the valid contributing first Gaussian by ray distance. |
| Camera | The compositor passes per-Gaussian lit features to the native rasterizer. A pixel accumulates `alpha × foreground transmittance × feature` in depth order. The HDR image also receives a background term. | Rays are integrated over their solid angles at each floor point. There is no camera compositing within this floor probe. |

The source locations are pinned at `a102f14c7e34b7bd5e421990e6f1593d39ebab83`. [Relighting setup](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/relighting.py#L114-L143) · [Gaussian origins](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/scene/gaussian_model.py#L313-L342) · [Origin shift](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/bvh/__init__.py#L61-L71) · [CUDA attenuation](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/bvh/src/trace.cu#L231-L254) · [Relighting feature compositing](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/gaussian_renderer/neilf_composite.py#L99-L150)

The comparison holds the 30,000-update B00 checkpoint, weather box, eight light assignments and S1 floor grid fixed. Both the aligned-plane rays and the rendered receiver path are measured with the published scene-unit distances and with the initial B00 metre distances. The rendered path evaluates the same explicit 16-sample solar disk from the Gaussian centres using the fork's native BVH. This retains the common narrow solar disk alongside the upstream origin and camera-compositing behavior. The camera composites visible and potential incident irradiance as features with the same alpha weights as RGB. Their ratio measures direct visibility before material and BRDF color. Each of the eight existing fixed cameras measures the floor points inside its frame. A nadir pinhole camera at 32 m projects the full aligned floor ROI and samples the in-frame post profiles.

For measured dark floor pixels, the first contributing caster on each Gaussian receiver's centre ray supplies its v2 group. The rasterized irradiance deficit assigns the pixel to the group with the largest deficit. The two false groups combine for the real versus false comparison, then split by their relative deficits. Missing and unattributed floor samples are retained and prevent the full-ROI gate from passing. The experiment reports captured-view maximum pixel weights for implicated casters. If the upstream-distance receiver gate fails above 5% and most false points are near the floor, the next job tries 0, 0.02, 0.05, 0.10 and 0.20 m in that order with the upstream near distance fixed. The first passing candidate terminates the search. The baseline and conditional job each have a 14-minute command limit. [Comparison entry point](compare_sun_receivers.py)

The B00 scale is 0.0698381065 scene units per metre. The two upstream distances are therefore about 0.716 m and 0.143 m. The queue job compares each distance pair in both receiver paths before considering a sweep. In the fixed-view result the denominator includes floor points outside the image as unmeasured, so report its coverage alongside the fraction. The nadir view supplies the common full-ROI decision. [Floor and caster figure entry point](plot_receiver_sun.py)

```bash
vendor=$(realpath "$vendor")
run=$(realpath "$run")
stage="$vendor/b00-receiver-sun-v1"
request="$vendor/requests/b00-production-v1.json"
checkpoint="$vendor/b00-production-tnt-v2/geometry-030000/geometry-030000.pt"
for phase in baseline offsets; do
  args=(/usr/bin/systemd-run --user --scope -p MemoryMax=10G -- /bin/bash "$run/gpu_stage.sh"
    "$vendor" "$stage/$phase" receiver-sun --request "$request" --checkpoint "$checkpoint" --output "$stage/$phase")
  if [[ "$phase" == offsets ]]; then
    args+=(--baseline "$stage/baseline/receiver-sun.json")
  fi
  printf -v queue_command '%q ' "${args[@]}"
  if [[ "$phase" == offsets ]]; then
    printf -v queue_command 'test -s %q && %s' "$stage/baseline/receiver-sun-metrics.json" "$queue_command"
  fi
  TRAINING_QUEUE_DIR="$QUEUE" bash .agents/skills/training-queue/scripts/training_queue.sh \
    add "$queue_command" --name "i2710-r3dg-receiver-sun-$phase" --provider codex --session "$SESSION" \
    --issue 2710 --resource all --idempotency-key "i2710/r3dg/b00-receiver-sun-v1/$phase"
done
# After the baseline completes
.venv/bin/python "$run/plot_receiver_sun.py" \
  --request "$request" --measured "$stage/baseline" --anchored "$vendor/b00-production-tnt-v2/direct-sun-v2" \
  --output "$stage/figures"
```

The contingent job checks the baseline metrics before launching and reads the baseline receipt to decide whether to sweep. The comparison validates the frozen request and checkpoint hashes before touching CUDA.

### B00 receiver comparison result

**Every light exceeded the 5% false-shadow threshold** in the nadir render with the upstream ray distances. Moving the aligned-plane rays to the upstream distances still yielded 94.94%–98.28% false occlusion. At the initial 5 mm distances, changing receivers from aligned-floor points to Gaussian centres and compositing in the nadir camera reduced the range to 41.34%–51.70%. Applying the upstream distances to the Gaussian rays reduced it further to 13.42%–47.86%. The direct-sun diagnostic therefore detects a substantial effect of the receiver choice alongside a remaining v2 failure. The CPU audit matched all eight ROI point sets to S1 within 0.000001 m and reproduced all eight original plane first-hit counts at 5 mm. [Full receipt, frame IDs, input hashes and CPU comparisons](receiver-sun-evidence.json) · [S1 baseline](https://github.com/Motoki0705/tennis-lab/blob/3ead3839ab006cf91b9f7389dc03d8a82badfbb2/knowledge/runs/run-court-weather-sun-gsir/shadow-v2-baseline-evidence.json)

| Azimuth / elevation | Floor ROI points | Nadir measured | Plane false, upstream distances | Nadir false, 5 mm | Nadir false, upstream distances | Nadir real groups, upstream distances | Fixed camera measured / false, upstream distances |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0° / 45° | 156,672 | 99.64% | 95.87% | 46.65% | 31.74% | 47.55% | 81.79% / 81.51% |
| 0° / 75° | 156,672 | 99.19% | 96.50% | 43.53% | 13.70% | 29.94% | 71.88% / 63.94% |
| 90° / 45° | 140,800 | 99.11% | 98.28% | 45.43% | 37.12% | 40.25% | 100.00% / 62.65% |
| 90° / 75° | 152,064 | 99.14% | 96.68% | 45.39% | 14.37% | 26.33% | 100.00% / 93.97% |
| 180° / 45° | 156,672 | 97.89% | 94.94% | 51.70% | 47.86% | 38.89% | 84.06% / 83.75% |
| 180° / 75° | 156,672 | 97.89% | 95.91% | 41.34% | 17.74% | 34.98% | 99.73% / 99.73% |
| 270° / 45° | 140,800 | 98.09% | 96.75% | 41.46% | 20.34% | 29.21% | 86.21% / 73.77% |
| 270° / 75° | 152,064 | 97.97% | 96.23% | 44.62% | 13.42% | 20.11% | 68.81% / 67.95% |

All percentages use the full floor ROI as the denominator. With the upstream distances, the largest false deficit at each of the 297,128 nadir samples assigned to false occlusion came from centres above the 0.188 m floor-alignment tolerance. The near-floor group still contributed some irradiance deficit, with 94 contributing casters across eight lights, and was dominant at zero false floor samples. The offset job recorded `skipped` and exited before tracing any candidates. The captures show where first-hit caster centres project in the source views. Positive raster weight confirms a contribution during capture reconstruction, while the physical identity and depth of individual casters remain unresolved. [Floor visibility across eight lights](figures/receiver-floor-visibility.png) · [Caster plan and side view](figures/receiver-caster-geometry.png) · [Caster centres on the source captures](figures/receiver-caster-captures.png)

| Caster group contributing to nadir irradiance loss with upstream distances | Unique centres | Positive weight in one or more of 429 captures | Max capture pixel weight p50 / p90 |
|---|---:|---:|---:|
| At least 5 m high | 3,705 | 3,279 | 0.134 / 0.736 |
| Outside the play area and its 0.5 m margin | 2,107 | 2,037 | 0.220 / 0.783 |
| Within 0.3 m of the net or posts | 538 | 514 | 0.301 / 0.854 |
| Near-floor false | 94 | 93 | 0.202 / 0.643 |
| Elevated false | 22,074 | 21,154 | 0.257 / 0.827 |

Elevated false centres had height p10/p50/p90 of 1.49/3.15/4.40 m. The RGB before relighting shows elevated splats obscuring parts of the projected floor, particularly in the nadir camera. The fixed-camera sample also includes foreground splats at the projected floor coordinates. A layer-specific floor mask or depth-qualified raster output would be needed to establish how much of the observed signal falls on a visible floor surface. [Nadir and fixed-camera RGB for the highest false fraction](figures/receiver-view-reference.png)

The four light conditions perpendicular to the net had 24 post-profile candidates in total. The nadir frame omitted the nominal posts and the outward offsets. Of seven complete profiles, four lacked a connected shadow interval and three had endpoints 0.60 m from the expected ends. The profile test recorded four failures, with the nominal left and right post shadows still unmeasured in this setup. The floor false-shadow fractions alone exceeded the allowance in all eight conditions. The v2 result paused production before A100 material fitting, 32-view geometry QA and 1,024-image generation.

The comparison ran for 81.64 s inside a 107.75 s queue allocation. Its 513,473 Gaussians included 451,503 weather-box casters. Peak device usage sampled via CUDA was 5.26 GiB and the separate nvidia-smi peak was 4,324 MiB. The Torch peak was 0.64 GiB allocated and 4.06 GiB reserved, and host RSS peaked at 1.98 GiB. The measured directory held 200,684,029 bytes at receipt time. The contingent job held the queue for 4.60 s with a sampled nvidia-smi peak of 0 MiB. The two jobs bring total local S2 queue occupancy to **3,060.72 s (0.8502 GPU hours)**. A100 GPU occupancy remains zero. [Timings, SHA-256 values and job records](receiver-sun-evidence.json)

### Aligned floor layer and common geometry comparison

`compare_sun_receivers.py --floor-layer` alpha-composites receivers whose centres are within ±0.1876802 m of the aligned floor. The visibility rays still use the full shared weather-box caster set, the official R3DG distances and the frozen 16-sample disks. The original eight fixed camera and solar assignments remain paired. The nadir camera keeps the 0.025 m ground-plane pixel pitch and expands to 665 × 1,011 pixels. The CPU preflight projected all 11,592 net and post profile samples into its frame. The runtime checks frame inclusion, finite potential irradiance, the same shadow intervals and both posts for all eight lights. It records the floor coverage and the counts for each individual profile. [Floor-layer entry point](compare_sun_receivers.py)

The common geometry comparison loads S1 and S2 at update 30,000 and the W2 static 3DGS PLY at update 30,000. The W2 pose, focal lengths and dimensions matched the 429 training captures, and the S1 checkpoint also named those 429 IDs. The comparison renders the four existing B00 smoke calibration cameras and the widened nadir camera with the same degree-3 SH renderer. It evaluates the mean of per-image, unmasked RGB PSNR at the 62 frozen holdout cameras. The input resolution is 959 × 539 for the holdout. The preceding 32-view formal QA remains a separate stage for relit images. [Comparison entry point and input hashes](compare_b00_geometries.py)

The volume for the common statistics includes centres from 0.5 to 5 m in height within 0.5 m of the play rectangle, using planar Euclidean distance. The opacity sum uses the activated sigmoid opacities. The transmittance comparison restricts casters to this volume, uses the frozen floor points and eight 16-ray solar disks with a 5 mm bias and near distance, and keeps the R3DG native transmittance cutoff of 0.9. A common downward caster normal admits the upper-hemisphere rays for all three geometry formats. This isolates the effect of the recorded ellipsoids and opacities in the selected volume. The floor-layer gate uses the S2 native caster normals and includes the entire weather box.

| Final geometry | Total Gaussians | In the weather box | In the comparison volume | Sum of opacity in that volume |
|---|---:|---:|---:|---:|
| S1 | 1,288,835 | 286,506 | 10,804 | 604.95 |
| S2 | 513,473 | 451,503 | 158,214 | 128,646.35 |
| W2 static | 410,638 | 75,184 | 4,404 | 292.11 |

The CPU preflight and the common GPU comparison agreed on the counts. The floor-layer and comparison jobs ran with `resource=all`, a 14-minute command limit and a 10 GiB host memory scope. Both completed at `07d7a8ad3c711be6796c5bbcc1deb0d30da4edce`. [Receipts, input and output hashes, and per-view measurements](floor-layer-and-geometry-evidence.json)

#### Floor-layer direct-sun result

**All eight lights failed v2 after separating the floor layer.** The 70,930 receivers within the alignment band were composited with visibility from the unchanged 451,503 casters. The nadir false-shadow fraction was 80.78%–94.34% of the full aligned floor ROI. Elevated centres dominated 1,079,475 of the false floor measurements across the eight lights and near-floor centres dominated 24,327. Every measured dark floor point was attributed to a caster group. The median visibility was zero for all eight nadir ROIs. [Floor-layer visibility across eight lights](figures/floor-layer-visibility.png)

| Azimuth / elevation | Floor ROI points | Nadir measured | Nadir false | Nadir real groups | Fixed camera measured / false | Complete post profiles |
|---|---:|---:|---:|---:|---:|---:|
| 0° / 45° | 156,672 | 96.59% | 87.55% | 8.26% | 81.78% / 81.78% | 3/6 |
| 0° / 75° | 156,672 | 97.44% | 91.64% | 5.79% | 71.36% / 71.35% | 3/6 |
| 90° / 45° | 140,800 | 95.28% | 93.20% | 2.08% | 100.00% / 85.00% | 3/6 |
| 90° / 75° | 152,064 | 96.96% | 93.84% | 3.12% | 100.00% / 92.65% | 6/6 |
| 180° / 45° | 156,672 | 96.74% | 80.78% | 15.96% | 83.92% / 79.93% | 6/6 |
| 180° / 75° | 156,672 | 97.96% | 93.64% | 4.32% | 99.64% / 99.64% | 6/6 |
| 270° / 45° | 140,800 | 98.05% | 94.34% | 2.80% | 85.88% / 83.40% | 6/6 |
| 270° / 75° | 152,064 | 98.97% | 94.06% | 4.91% | 68.70% / 66.89% | 6/6 |

The widened nadir frame included all 48 post-profile candidates. Thirty-nine yielded finite floor visibility over all 161 samples. Their connected dark intervals reached the end of the probe, 0.60 m past the predicted endpoint in each case. Nine positive-X profiles lacked floor irradiance coverage with the receiver layer. The four previously applied perpendicular conditions and the four additional parallel conditions all failed the post check. The ground alignment tolerance is 0.188 m. [Per-profile visibility coverage and intervals](floor-layer-and-geometry-evidence.json)

Among assigned real caster groups, positive maximum pixel weights in the 429 source captures were found for 37/38 centres at or above 5 m, 2,666/2,784 beyond the play rectangle's 0.5 m margin, and 336/340 within 0.3 m of the net or posts. The largest capture weights in those groups were 0.983, 0.990 and 0.990. The corresponding largest weights and distributions are also recorded per light. The centre rules describe the v2 classification and keep physical object identities unresolved. [Capture contribution measurements](floor-layer-and-geometry-evidence.json)

#### Shared geometry results and stop condition

| Azimuth / elevation | S1 mean transmittance | S2 mean transmittance | W2 static mean transmittance |
|---|---:|---:|---:|
| 0° / 45° | 0.9803 | 0.0000 | 0.8303 |
| 0° / 75° | 0.9844 | 0.0000 | 0.8832 |
| 90° / 45° | 0.9736 | 0.0000 | 0.8031 |
| 90° / 75° | 0.9815 | 0.0000 | 0.8801 |
| 180° / 45° | 0.9771 | 0.0000 | 0.9060 |
| 180° / 75° | 0.9827 | 0.0000 | 0.9138 |
| 270° / 45° | 0.9737 | 0.0000 | 0.9092 |
| 270° / 75° | 0.9830 | 0.0000 | 0.9162 |

The common airborne-volume trace uses R3DG's native rule that returns zero when cumulative transmittance falls below 0.9. S2 produced zero disk-weighted transmittance at every sampled floor point in every condition under this rule. Mean holdout PSNR was **27.23 dB for S1, 15.16 dB for S2, and 27.41 dB for W2 static**, on the same 62 captures. The five unrelit views for S2 show that the problems extend to novel-view reconstruction. The experiment used one scene and one trained checkpoint per method. The results leave the individual contributions of the geometry losses and density rules unresolved. [Four matched calibration cameras and nadir](figures/geometry-comparison.png) · [Capture-level PSNR and solar measurement counts](floor-layer-and-geometry-evidence.json)

| Shared queue stage | Stage wall time | Queue occupancy | Device peak via CUDA | nvidia-smi peak | Torch allocated / reserved | Host RSS | Output bytes at receipt |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aligned floor layer | 23.51 s | 48.07 s | 4.83 GiB | 3,888 MiB | 0.65 / 3.63 GiB | 2.01 GiB | 91,419,405 |
| Common RGB and transmittance | 10.92 s | 20.63 s | 3.01 GiB | 804 MiB | 0.64 / 1.81 GiB | 2.05 GiB | 6,586,976 |

The two jobs used 68.69 s of local queue time, bringing the S2 ledger to **3,129.42 s (0.8693 local GPU hours)**. A100 consumption is zero. The failed direct-sun gate pauses A100 material fitting, 32-view QA and 1,024-image generation. The supported choices are to record the current S2 configuration as unqualified for B00, to rerun all 30,000 geometry updates with approved standard 3DGS density settings, or to first isolate the normal-gradient criterion over 3,000 updates. The last option has a matched reference run of 324.64 s of queue time and 4.23 GiB device peak. A new setting and the associated rerun require a parent decision. [Existing real-scene timing and density controls](tnt-geometry-evidence.json)

### Airborne geometry during the S2 fit

The same centre and opacity measurements were applied to 15 checkpoints from the corrected geometry recipe. The snapshots at 3,000, 6,000 and 9,000 follow scheduled opacity resets. The opacity sum recovered after the final density event at step 9,900, with the Gaussian inventory fixed at 513,473 from 12,000 onward. [Checkpoint SHA-256 values, bytes and unrounded measurements](airborne-timeline.json) · [CPU audit entry point](summarize_b00_geometry.py)

| Update | Total Gaussians | In the weather box | In the comparison volume | Sum of opacity in that volume |
|---:|---:|---:|---:|---:|
| 500 | 217,407 | 72,880 | 7,524 | 990.72 |
| 1,000 | 344,206 | 223,841 | 55,993 | 22,061.30 |
| 1,500 | 609,056 | 479,812 | 148,847 | 82,022.86 |
| 2,000 | 820,615 | 686,867 | 228,776 | 134,574.74 |
| 2,500 | 958,604 | 823,482 | 278,475 | 165,930.80 |
| 3,000 | 1,048,354 | 916,469 | 317,577 | 3,165.25 |
| 6,000 | 1,048,445 | 937,969 | 345,632 | 3,437.80 |
| 9,000 | 692,515 | 613,661 | 203,577 | 2,031.58 |
| 12,000 | 513,473 | 450,713 | 158,118 | 115,835.14 |
| 15,000 | 513,473 | 450,995 | 158,164 | 119,865.38 |
| 18,000 | 513,473 | 451,131 | 158,200 | 122,777.01 |
| 21,000 | 513,473 | 451,275 | 158,210 | 124,946.66 |
| 24,000 | 513,473 | 451,394 | 158,196 | 126,445.19 |
| 27,000 | 513,473 | 451,474 | 158,202 | 127,682.81 |
| 30,000 | 513,473 | 451,503 | 158,214 | 128,646.35 |

The growth is concentrated in the active density phase. S2's 0.001 `percent_dense` gives a 0.024 m clone-versus-split cutoff versus roughly 0.242 m for S1 and W2. S2 ends densification at 10,000 and admits candidates via either the image-space gradient or a normal-gradient threshold of `1e-8` in the corrected Tanks and Temples recipe. S1 and W2 use the image-space criterion and end at 15,000, with respective starts of 500 and 2,000. The fixed snapshots lack lineage between Gaussians and a controlled ablation. They establish when the elevated population grew, with the individual effects of the smaller cutoff, the normal criterion and changes in geometry loss still unresolved. [Verified training settings](#why-b00-density-grew) · [R3DG clone and split conditions](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/scene/gaussian_model.py#L781-L882)

The pinned upstream script directory provides DTU, NeRF Synthetic, Synthetic4Relight and Tanks and Temples recipes. The Tanks and Temples command selects the Barn, Caterpillar, Family and Truck scenes and enables object-mask entropy. Its COLMAP loader multiplies images by the masks. The published set has no unbounded outdoor recipe. The B00 geometry run uses the authorized unmasked captures and retains the learned full scene, so reconstruction of background trees at the wrong depth remains a plausible explanation for some elevated splats. [Published recipes](https://github.com/NJU-3DV/Relightable3DGaussian/tree/a102f14c7e34b7bd5e421990e6f1593d39ebab83/script) · [Tanks and Temples command](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/script/run_tnt.sh#L3-L17) · [COLMAP loader mask](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/scene/dataset_readers.py#L105-L116)

The corrected S2 geometry stages through 30,000 occupied 2,249.75 s (0.625 GPU hours). For a possible retrain with standard 3DGS density rules, W2's completed static path took about 0.35 GPU hours and the S1 geometry path took about 0.92 hours based on its 7,000-update stage time plus queue occupancy for the remaining stages. That gives a 0.35–0.92 hour observed reference range for analogous fits. The proposed R3DG rule change has unknown throughput and peak population. A controlled test of the normal-densification criterion would use the existing corrected 3,000-update trial as a comparison. [S1 stage timings](../run-court-weather-sun-gsir/README.md#30000更新での直射再判定)

### Short density ablation and capture PSNR audit

The diagnostic arms use the same B00 request, 429 training captures, seed 42, and 30,000-update learning-rate schedule as the archived corrected run. The cloned and split Gaussian candidate rules change as follows. Training ends at the diagnostic 6,000-update boundary for each arm, with 1,000-update checkpoints and a same-arm resume verified at 3,000. All arms keep the existing geometry losses, the 10,000-update densification limit, and the optimizer and RNG state contracts. [Isolated ablation fork](https://github.com/Motoki0705/Relightable3DGaussian/commit/65ee5a2721fe85754c65dc3f1db428c96870dcc2) · [Queue entry and checkpoint checks](run_b00_density_diagnostic.py)

| Geometry fit | Candidate selection | `percent_dense` |
|---|---|---:|
| Archived official settings | Image-space gradients or normal gradients ≥ `1e-8` | 0.001 |
| Screen gradients only | Image-space gradients | 0.001 |
| `percent_dense` change | Image-space gradients or normal gradients ≥ `1e-8` | 0.01 |
| Both changes | Image-space gradients | 0.01 |

The ablation fork adds the three opt-in geometry arms and supports disabling the normal criterion in both cloning and splitting. The CPU preflight verified that each arm changes only the named settings and that a normal-only candidate is excluded by the screen-gradient condition. Training uses the original `f8bb9c0` native wheel build. The binary hashes and the archived geometry and display fork commits are pinned separately. [Runtime and licence pins](vendor.json)

All 491 captured PNGs were verified as 959 × 539 8-bit RGB and had no orientation, ICC, or gamma metadata. The same capture camera loader supplies the target bytes divided by 255. The shared S1/S2/W2 PSNR path uses the same K, pose, black background, degree-3 SH rendering, and per-image mean squared error on the full RGB frame. It clamps the prediction to [0, 1] for scoring. The geometry path has no exposure adjustment, display transform, or evaluation mask. The diagnostic evaluation scores all 429 training captures and 62 holdout captures for each geometry checkpoint. Six representative views per checkpoint also compare raw RGB and PSNR from the native S2 training renderer with the shared renderer. The available S1 and W2 archives have no geometry checkpoint at exactly 3,000 or 6,000. [Capture pathway](https://github.com/Motoki0705/Relightable3DGaussian/blob/d6d5c46f103a6e20f760afc10d484fb4109ded76/tennis_s2/data.py#L54-L89) · [Reference evaluation entry](evaluate_b00_capture_psnr.py) · [Common RGB comparison](compare_b00_geometries.py)

The first reference evaluation exited because the 6,000 checkpoint digest was mistyped in its command. The queue replay shows `…e36f5620230…` in the argument, while the archived receipt and the SHA-256 recomputed from the checkpoint both contain `…e36f5820230…`. Its log records the 3,000-update mean scores (7.7145 dB training and 7.6909 dB holdout) before the aggregate receipt was written. The retry takes the SHA-256 values directly from the archive for the same 3,000, 6,000 and 30,000 checkpoints and publishes each result before starting the next. The initial failed job spent 66.70 s in the shared queue. The six fits are capped at eight minutes each, the common arm evaluation at six minutes and the reference retry at 200 seconds. The total command limits with termination grace and the measured failure are 59 minutes 7 seconds. [Comparison figure and score verification](plot_b00_density_diagnostic.py)

### Density diagnostic results

Turning off normal-gradient candidate selection reduced the airborne Gaussian count by **96.5–96.7%** at `percent_dense=0.001` and by **81.7–82.5%** at `0.01` relative to the corresponding run with normal gradients. Raising `percent_dense` alone also lowered the count by **80.0–81.0%**. At 6,000 updates the screen-only and combined arms had 11,431 and 12,047 airborne Gaussians, compared with 345,632 in the official reference. The test identifies normal-gradient candidate selection as the larger of the two contributors to early airborne density in this B00 fit.

| Updates | Candidate rule change | Total Gaussians | Airborne Gaussians | Airborne opacity sum | Train PSNR (dB) | Holdout PSNR (dB) |
|---:|---|---:|---:|---:|---:|---:|
| 3,000 | Official reference | 1,048,354 | 317,577 | 3,165.25 | 7.7145 | 7.6909 |
| 3,000 | Screen gradients only | 149,191 | 11,085 | 108.77 | 8.7102 | 8.7006 |
| 3,000 | `percent_dense=0.01` | 193,913 | 63,493 | 634.68 | 7.9831 | 7.8576 |
| 3,000 | Both changes | 153,086 | 11,140 | 109.51 | 8.8124 | 8.7953 |
| 6,000 | Official reference | 1,048,445 | 345,632 | 3,437.80 | 7.5871 | 7.5483 |
| 6,000 | Screen gradients only | 148,830 | 11,431 | 112.73 | 7.5523 | 7.5370 |
| 6,000 | `percent_dense=0.01` | 180,386 | 65,841 | 658.33 | 7.6093 | 7.5016 |
| 6,000 | Both changes | 165,867 | 12,047 | 119.14 | 7.7042 | 7.6823 |

Holdout PSNR improved by 0.17–1.10 dB across the arms at 3,000 updates. At 6,000 the differences were −0.0113 dB for screen gradients, −0.0468 dB for `percent_dense`, and +0.1340 dB for both. All eight compared checkpoints follow an opacity reset and have maximum opacity 0.01. The current 30,000-update reference, after opacity recovered, scored **21.85 dB train and 15.16 dB holdout**, a gap of 6.69 dB. A sustained holdout gain and the cause of the 30,000-update gap remain unresolved. The direct-sun v2 result above applies to the 30,000-update reference.

The recorded camera draws matched for all 6,000 updates of each arm. The CPU audit verified all nine checkpoint hashes and recomputed the airborne inventories with the same court transform. The reported train and holdout means were checked against the same ordered 429 and 62 capture IDs respectively. On the six probes per checkpoint, the native S2 and shared evaluation renderers matched exactly in raw RGB and PSNR (54 pairs). This makes a renderer mismatch unlikely on the verified capture path. [Results, resource measurements, and raw receipt hashes](density-diagnostic-evidence.json)

![Gaussian counts, airborne opacity and capture PSNR for four B00 density settings before and immediately after opacity resets](figures/density-diagnostic-with-pre-reset.png)

| Completed stage | Queue occupancy (s) | Median update wall time (s) | Peak sampled device use (GiB) | Measured output (MB) |
|---|---:|---:|---:|---:|
| Screen gradients only, 0–3,000 | 291.15 | 0.0724 | 2.17 | 342.55 |
| Screen gradients only, 3,000–6,000 | 189.89 | 0.0529 | 2.21 | 321.57 |
| `percent_dense=0.01`, 0–3,000 | 212.78 | 0.0520 | 2.74 | 588.23 |
| `percent_dense=0.01`, 3,000–6,000 | 161.81 | 0.0422 | 2.72 | 453.59 |
| Both changes, 0–3,000 | 254.70 | 0.0728 | 2.17 | 347.79 |
| Both changes, 3,000–6,000 | 183.83 | 0.0510 | 2.43 | 348.39 |
| Reference capture evaluation, retry | 47.63 | — | 4.85 | 0.34 |
| Three-arm capture evaluation | 45.00 | — | 2.46 | 0.36 |

The diagnostic occupied **1,453.49 s (0.4037 local GPU hours)** including the failed reference attempt. The highest independent nvidia-smi sample was 3,964 MiB, and peak measured host RSS was 2.70 GiB. S2 cumulative occupancy through these jobs was **1.2730 local GPU hours and 0 A100 GPU hours**. Each job stayed within 15 minutes.

From the worktree root, regenerate the figure and verify the recorded comparisons.

```bash
vendor=outputs/court_detection/campaign/weather-sun-ablation-v1/vendor/r3dg
study="$vendor/b00-density-diagnostic-v1"
pre_reset="$vendor/b00-density-pre-reset-v1"
.venv/bin/python -B knowledge/runs/run-court-weather-sun-r3dg/plot_b00_density_diagnostic.py \
  --reference "$study/reference-psnr-retry" --measured "$study/arm-psnr" \
  --pre-reset "$pre_reset" --output "$pre_reset/figures/density-diagnostic-with-pre-reset.png"
```

### Before the first opacity reset

The four 2,000-update checkpoints survived the December 5 restart. The CPU audit checked every checkpoint's SHA-256, seed and effective settings against the archived inputs. The first 2,000 camera draws matched for each arm. Maximum opacity was 1.0 in all four states. The completed GPU reports used the same ordered 429 training and 62 holdout captures as the 3,000- and 6,000-update comparison. The native and shared renderers matched exactly in RGB and PSNR on the 24 representative camera and checkpoint pairs.

| Settings | Total Gaussians | Airborne Gaussians | Airborne opacity sum | Train PSNR (dB) | Holdout PSNR (dB) | Holdout change vs reference (dB) |
|---|---:|---:|---:|---:|---:|---:|
| Official reference | 820,615 | 228,776 | 134,574.74 | 16.6832 | 15.2966 | 0.0000 |
| Screen gradients only | 144,584 | 9,706 | 2,274.35 | 16.9036 | 15.6755 | +0.3788 |
| `percent_dense=0.01` | 257,412 | 83,040 | 54,909.62 | 15.0533 | 13.9146 | −1.3821 |
| Both changes | 146,084 | 9,703 | 2,380.62 | 16.8819 | 15.6206 | +0.3239 |

Screen gradients alone reduced the airborne count by 95.8% and gained 0.38 dB on holdout before the first reset. Increasing `percent_dense` alone lowered the airborne count by 63.7% and lowered holdout PSNR by 1.38 dB. Changing both settings produced nearly the same airborne count as the screen-only arm and gained 0.32 dB over the reference. These results apply to B00 at seed 42 and step 2,000. The 30,000-update geometry and direct-sun outcomes for the changed rules remain unmeasured.

The four measurements occupied **138.74 s (0.0385 local GPU hours)**. Peak sampled device use was 2.79 GiB, peak nvidia-smi usage was 1,860 MiB and peak host RSS was 2.23 GiB. S2 cumulative occupancy reached **1.3116 local GPU hours and 0 A100 GPU hours**. The capture reports and per-image scores are under `b00-density-pre-reset-v1` in the vendor output directory. [Evaluation receipts, resource measurements and exact scores](density-pre-reset-evidence.json)

### Prepared screen-gradient-only geometry continuation

The [continuation planner](plan_b00_screen_geometry.py) starts from the measured 6,000-update screen-only checkpoint (`70f8531a9b1946fc81b34e138ba145f87df6ec7999559b082ad1824db5ea94c8`). Its checkpoint, optimizer, camera order and seed match the candidate production recipe. The fork's explicit `--screen-gradients-only` option permits the same geometry settings through 30,000 updates. It uses the original training wheels and keeps `percent_dense=0.001`, the other optimizer settings, and the 10,000-update densification boundary. [Fork commit](https://github.com/Motoki0705/Relightable3DGaussian/commit/50f4e49da2c69dc6a9bdbe569f29a55937081735) · [Source and binary pins](vendor.json)

Eight 3,000-update segments cover steps 6,001–30,000 and save every 500 updates. Each queued segment checks its input settings and checkpoint SHA-256 and writes a completion receipt after checking the saved checkpoint and its predecessor. The final checkpoint feeds the capture PSNR and eight-light direct-sun v2 trace. The floor-layer stage verifies the trace receipt and uses the same final checkpoint digest, frozen receiver plan and lighting. The two direct-sun measurements report their own v2 verdicts. Every job reserves all GPU slots, has a 56-minute timeout and runs in a 10 GiB memory scope with the existing 13 GiB device and 8 GiB RSS checks.

The measured screen-only 3,000-update segment times give a planning range of **0.42–0.65 local GPU hours** for the remaining 24,000 updates by simple extrapolation. The actual cost depends on later density and rendering. The dry run checked the pinned inputs, fork checkouts and all eleven job commands. Submission awaits the decision on production geometry. The historical B00 direct-sun result still gates material fitting and image generation.

```bash
vendor=outputs/court_detection/campaign/weather-sun-ablation-v1/vendor/r3dg
.venv/bin/python -B knowledge/runs/run-court-weather-sun-r3dg/plan_b00_screen_geometry.py --vendor "$vendor"
```

### meiji-ia material fitting and rendering

LSF CPU job **3554** completed the A100 environment preparation in 503 s of LSF run time. The isolated environment uses the same lock with Python 3.11.15, Torch 2.9.1+cu130 and torchvision 0.24.1+cu130. It compiled with nvcc 13.2.86 and GCC 11.2.1, compared with nvcc 13.0.88 and GCC 13.3.0 locally. The BVH, rasterizer and KNN wheel SHA-256 values and their native sm_80 cubins were checked on the server. The A100 fixture and material GPU measurements are pending. Remote GPU occupancy remains zero. [Environment script](prepare_meiji_r3dg.sh) · [Build and artifact pins](vendor.json)

Production material fitting requires a passing v2 receipt for the geometry, the 64-direction visibility cache and the frozen captures. Run the full 10,000 updates in the A100 process and save resumable checkpoints. The A100 launcher may use the allocated memory with the same FP32 settings, scene, direction counts, BRDF computation and update order. Rendering requires the matching frozen geometry and the v2 receipt. Full generation is gated by the 32-view formal geometry QA. The end-to-end GPU-hour estimate remains scenario-based until geometry and the full-density A100 runtime are measured.
