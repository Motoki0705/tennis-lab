# B00 appearance generation and quality checks

The fixed view manifest and the Court JPEG publisher come from the [foundation run](../run-court-weather-sun-foundation/README.md).

## Verification design

| Contract | Failure to detect | Verification |
| --- | --- | --- |
| A0 and vendor geometry are paired by physical KP14 identity at the native camera raster | A known subpixel shift is lost, a missing line or view is treated as zero displacement, or a camera-relative label changes the physical intersection | CPU images with independently specified stripe edges and translation, a blank image, the actual frozen B00 calibration views, and the existing projection and file-boundary tests |
| A committed shard has the exact edited IDs, immutable inputs, and valid RGB JPEGs | The later shard fails and a completed shard is rendered again, a retry changes its IDs, or corrupt, wrong-size, extra, missing, or untouched JPEGs reach publication | A fake subprocess and a small fixture through the real foundation publisher, with the upstream 1,024-ID baseline check represented by a fixture |
| Weather is composited from occlusion-qualified RGB contributions and transmittance | Empty layers alter RGB, particles behind a surface show through, or a premultiplied value is transfer-encoded a second time | CPU arrays with known layers, analytically calculated transfer values, and an explicit proxy hit or sky |
| Color QA preserves raw diagnostics and measures the specified region | Invalid EXR pixels disappear from the denominator, or a hue wrap gives a wrong color difference | A native-float EXR fixture, and independent CIEDE2000 reference pairs |

The run-local pytest cases use small fixtures and target a few seconds per case. Run them from the repository root using the project Python.

## Reference anchors and no-edit QA

Run these commands from the repository root. Set `INPUTS` to the read-only
foundation input directory, `VIEW_SHA` to its pinned manifest SHA-256,
`B00_SCENE` to the accepted scene root, and `QA_REFERENCE` to a new directory.
The reference command reads the expected A0 bytes and sparse row from the
packed store and checks the pinned scene alignment and render configuration.

```bash
export PYTHONPATH=.
.venv/bin/python -B knowledge/runs/run-court-weather-sun-generation/qa_anchors.py \
  --inputs "$INPUTS" --view-manifest-sha256 "$VIEW_SHA" \
  --scene-root "$B00_SCENE" --output "$QA_REFERENCE"
```

The reference JSON lists all 14 physical intersections per view. The candidate
window follows each projected paint line away from the intersection. A rising
and falling luminance edge establish the stripe in each cross-section. The fit
uses a local consensus across cross-sections and estimates both edges before
intersecting their centerlines. The JSON records the windows, fitted positions
and reasons for missing points. The frozen reference provides the stripe
shapes and loci used to match the edited raster.

The per-view NPZ contains boolean masks at 959×539. `court-000` and `court-001`
are clipped geometric footprints. `line_core` contains fitted stripe samples,
`line_band` extends the stripes, and `court_near_line` samples the adjacent
court surface. `sky_candidate` flags bright pixels connected to the top of the
image, `fence_candidate` proposes textured areas beside the court, and
`post_candidate` follows projected regulation net posts. The last three masks
carry `needs_review: true`. Their geometry or appearance alone cannot
establish that they identify the intended surface.

For QA, put the method's fixed calibration outputs in `VENDOR_QA` as
`<base_sample_id>.jpg` or `<base_sample_id>.exr`. Choose the corresponding
`--vendor-format`. JPEGs use the sRGB transfer function. EXR accepts
linear-light RGB with sRGB/Rec.709 primaries from the shared display pipeline
before its transfer function. FFmpeg reads float values directly. The report
retains out-of-range and nonfinite pixel counts and measures color difference
in the display range without applying tone mapping. Use `--patch` repeatedly
to select frozen ROI names. The report measures median linear luminance and
CIEDE2000 between the median patch RGB colors in D65 Lab. Contrast uses the
line and adjacent surface medians. [CIEDE2000 reference](https://www.hajim.rochester.edu/ece/sites/gsharma/ciede2000/)

```bash
.venv/bin/python -B knowledge/runs/run-court-weather-sun-generation/qa_metrics.py \
  --inputs "$INPUTS" --view-manifest-sha256 "$VIEW_SHA" \
  --anchors "$QA_REFERENCE/qa-anchors.json" \
  --vendor-dir "$VENDOR_QA" --vendor-format jpeg \
  --patch court-000 --patch court-001 --output "$QA_REPORT"
```

W1, W2, S1, and S2 use `a0_court_stripes_v2` for intersection geometry. The two
A0 paint stripes are fitted from the frozen A0 bytes. Each stripe and its
2-native-pixel shoulder defines a template. Search is centred on the
detected A0 intersection and accepts a displacement within 9 native pixels.
Both stripes must agree on a local translation. Each requires masked
luminance correlation of at least 0.55 and a standard deviation of at least
0.006 linear light and 20% of its A0 value. A subpixel parabola refines the
joint peak. The same matcher measures the A0 reference offset and the vendor
offset. The measurement compares their intersection positions in the native
raster before scaling the long edge to 512. A missing stripe, inconsistent
translation, or an out-of-window match records a missing intersection.

The no-edit gate requires a complete finite vendor inventory, a numeric
displacement p95 of at most 2 px at long edge 512, and at most `floor(0.05 *
A0 anchors)` vendor misses. On the frozen 88 A0 anchors this permits four
vendor misses. Calibration views 11, 21, and 22 have zero A0 anchors. Their
geometric measurements are missing with the stored reasons, and they still
contribute to inventory, color, and coverage measurements. The report carries
the rule and thresholds alongside raw metrics. Exit 1 indicates a failed gate.
For an edited image, report the same intersection measurements and recovery
counts as visibility diagnostics. The structural gate uses the no-edit images.
The black fraction uses the configurable linear black level. Clip fractions
count any channel at or beyond the display endpoints. In addition to whole-frame
rates, the report shows each court footprint and the fraction of new black
pixels relative to A0.

### Known-shift verification on the frozen B00 anchors

Each of the 88 detected A0 intersections was evaluated on decoded linear
luminance with bilinear shifts of 0 and ±1, ±2, and ±3 px at long edge 512
along the horizontal, vertical, and both diagonal axes. A diagonal shifts
each component by the stated amount. The baseline fits used the original
8-native-pixel window. Failure counts locate the stage that first failed.

| Rule, shifts through ±2 px | Edge detection | Line fit | Intersection | Acceptance | Missing / attempts | Error p95 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy fit centred on v3 | 37 | 222 | 61 | 180 | 500 / 1,496 | 3.613 |
| Legacy fit centred on A0 | 28 | 221 | 111 | 95 | 455 / 1,496 | 3.663 |
| Matched A0 paint stripes | 0 | 0 | 0 | 0 | 0 / 1,496 | 0.198 |

| Shift direction | ±1 px worst error p95 | ±2 px worst error p95 | ±3 px worst error p95 | Missing at ±3 px |
| --- | ---: | ---: | ---: | ---: |
| Horizontal | 0.033 | 0.058 | 0.076 | 0 / 176 |
| Vertical | 0.100 | 0.228 | 0.464 | 0 / 176 |
| Diagonal, same signs | 0.113 | 0.258 | 0.456 | 0 / 176 |
| Diagonal, opposite signs | 0.108 | 0.263 | 0.417 | 2 / 176 |

Zero shift recovered all 88 points at zero error. Every case through ±2 px
satisfied the 5% missing and 0.5 px error-p95 limits. Individual shift cases
and detailed failure reasons are in the [validation report](qa-shift-validation.json).

```bash
.venv/bin/python -B knowledge/runs/run-court-weather-sun-generation/qa_shift_validation.py \
  --inputs "$INPUTS" --view-manifest-sha256 "$VIEW_SHA" \
  --anchors "$QA_REFERENCE/qa-anchors.json" --output "$SHIFT_REPORT"
```

## Training-image shard protocol

Use one output root per fixed method/configuration. Set `CHECKPOINT` to the
generator's checkpoint or to a file pinning its checkpoint inventory, and
`SETTINGS` to its JSON settings. `GENERATOR_INFO` is a JSON object with a full
`generator_commit` and object-valued `dependencies` and `weights`. Set
`GENERATION` to the output root and pass the vendor adapter's argv after `--`.

```bash
.venv/bin/python -B knowledge/runs/run-court-weather-sun-generation/shards.py \
  --inputs "$INPUTS" --view-manifest-sha256 "$VIEW_SHA" \
  --condition "$CONDITION" --method "$METHOD" --shard-size 64 \
  --checkpoint "$CHECKPOINT" --settings "$SETTINGS" \
  --generator-info "$GENERATOR_INFO" --output "$GENERATION" \
  -- "$VENDOR_PYTHON" "$VENDOR_ADAPTER"
```

The runner appends `--request PATH`. The request schema is
`court_weather_sun_shard_request_v1`. Each `samples` item carries the base ID,
A0 JPEG hash, dimensions, row-major `K` and `camera_to_nht_scene`, and the
frozen `weather` or `sun` assignment for this condition. The adapter writes
one strictly decoded RGB JPEG per requested ID to `output_directory`. It
writes `result_path` with schema `court_weather_sun_shard_result_v1` and one
`peak_vram_mib` field. Use JSON `null` when peak VRAM is unavailable.
Setting and checkpoint files are referenced by path and SHA-256 in the
request. The runner records the vendor exit status and stdout/stderr in the
attempt directory.

Rerun the same command to resume. A changed plan requires a new output root.
The runner checks committed receipts and JPEG hashes before reuse. A failed
shard remains absent from the committed inventory, and the next attempt
requests the same IDs. Historical failures and recoveries stay in
`attempts/`. After the full edit inventory is committed, pass
`$GENERATION/publication/edited-jpegs` and
`$GENERATION/publication/provenance.json` as the foundation publisher's
`--edited-jpegs` and `--provenance`. [Foundation publication](../run-court-weather-sun-foundation/README.md#共通の視点とデータ公開)

## Weather composition

`visible_weather` accumulates per-sample weather layers in camera-Z order,
before the first proxy surface hit. Use positive finite proxy depths for
hits and `+inf` for known open rays. Particle and proxy Z share camera, units
and sampling grid. If working at subpixels, use matched layer and proxy
samples and reduce the composed colors afterwards. See the
[NHT render contract](../../../src/synthetic_data_generation/rendering/nht/README.md)
for the meaning of its existing expected depth.

`composite_weather` takes premultiplied weather RGB and transmittance.
Declare `background_space`, `working_space` and `output_space` explicitly.
For nominal sRGB A0, pass `SRGB` for the background and `LINEAR_SRGB` for
the working space to blend in display-linear light. The weather layer must
already be in the working space. The layer receives no second transfer
function, and output-range handling belongs to the caller. The
[weather strength record](weather-strength.json) holds the pending weak and
medium calibrations.

## Run-local tests

```bash
export PYTHONPATH=knowledge/runs/run-court-weather-sun-generation:.
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m pytest -q -n 0 --durations=5 \
  knowledge/runs/run-court-weather-sun-generation
```
