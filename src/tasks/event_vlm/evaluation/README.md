# Event VLM validation

Run the A1 classification question on `event-vlm-sft-v1` with the four pinned
model families. The evaluation entry point accepts `val` and reads the release
through `Release.evaluation`. It uses the [SFT chat and model adapter](../sft/README.md)
with the non-thinking generation prefix.

## Inference

Install the [pinned Transformers environment](../vlm_inputs/README.md#environment)
on the GPU host and populate its local Hub cache with the checkpoint snapshots.
The evaluator uses one CUDA device, BF16 weights and greedy decoding. On meiji-ia,
run it under an [exclusive LSF GPU job](../../../../.agents/skills/tennis-meiji-ia/references/jobs.md).

```bash
python -m src.tasks.event_vlm.evaluation run \
  --dataset "$val_root/event-vlm-sft-v1" --inputs "$val_root" \
  --sha256 "$val_manifest_sha256" --model M2 --cache "$hf_cache" \
  --batch-size 4 --output "$output"
```

`--checkpoint` accepts a local Hugging Face model directory or a PEFT LoRA
adapter directory. Install a Transformers-compatible `peft` in the
Transformers environment to evaluate an adapter. For a model directory, supply
the merged or full SFT/CPT weights. The selected model family determines the
pinned tokenizer, processor and chat template in either case.

The defaults are 8 fps, 1 s on either side, 640×360, cam0 for tennis and
cam0 then cam3 for soft tennis. Use `--fps`, `--before-s`, `--after-s`,
`--size 640x360`, `--views soft_tennis=cam3,cam0` and `--show-upstream-kind` to
override them. `--views cam0` applies to both sports. A JSON `--config` can
specify `fps` as `[numerator, denominator]`, `before_s`, `after_s`, `size` as
`[width, height]`, `tennis_views`, `soft_tennis_views` and `show_upstream_kind`.
Explicit flags override the file. The default output and total token budgets
are 128 and 8,192. `--limit` selects a fixed subset ranked by candidate ID hash,
with the first example from each source placed at the front.

The experimental `--engine vllm` path uses native video support for M2, M3
and M4 in vLLM 0.34.0, with a compatible processor stack in a separate
environment. Supply the same decode libraries and model snapshots as the
Transformers run. Use a merged checkpoint for adapted weights on this path.
Before using it for a full run, compare results on the same 64 val samples.

```bash
python -m src.tasks.event_vlm.evaluation compare \
  --reference "$transformers/raw.jsonl" --optimized "$vllm/raw.jsonl" \
  --output "$parity_report"
```

Agreement counts exact parsed labels across all 64 cases. Failed parses or
illegal labels contribute no matches. Eligibility requires at least 95% label
agreement and at most 2 percentage points of parse-error-rate difference.

## Saved output and scoring

`raw.jsonl` preserves generation text as decoded before the stop token, along
with reference labels, input pins, generation settings and token counts.
Visual tokens count the placeholders filled by the video encoder. Generation
counts include a returned stop token. Times shared by a batch are apportioned
equally to its rows. The measured device memory is the sampled peak in MiB.
`run.json` includes load and wall time. `SHA256SUMS` records artifact hashes.

```bash
python -m src.tasks.event_vlm.evaluation rescore \
  --raw "$output/raw.jsonl" --output "$rescored"
```

The scorer requires one JSON object with `status`, `kind` and `subtype`.
It records malformed objects as `parse_error` and illegal status or label
combinations as `invalid_label`. The rejection rate counts `no_event` and
`unresolved`. Classification accuracy and class metrics use rows with a
resolved reference, with every failed or rejected prediction counted as a
miss. Macro-F1 averages classes with reference support in the reported group.
The status confusion matrix includes every row.

## Val-only transport

The bundle CLI stages `val/examples.jsonl`, its manifest projection, and
only the Web and Meiji windows referenced by those rows. It checks the pinned
release and media hashes before packaging. `unpack` checks the archive and
manifest SHA-256 and validates the extracted file set and hashes before
exposing the dataset directory.

```bash
python -m src.tasks.event_vlm.evaluation.val_bundle pack \
  --data-root "$source_data_root" --release-sha256 "$release_sha256" \
  --archive "$archive" --receipt "$receipt"
python -m src.tasks.event_vlm.evaluation.val_bundle unpack \
  --archive "$archive" --destination "$val_root" \
  --archive-sha256 "$archive_sha256" --manifest-sha256 "$val_manifest_sha256"
```
