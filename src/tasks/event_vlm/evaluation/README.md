# Event VLM validation

Run the A1 classification question on `event-vlm-sft-v1` with the four pinned
model families. The evaluation entry point accepts `val` and reads the release
through `Release.evaluation` and uses the [SFT A1 question](../sft/README.md).

## Inference

M1 uses the [pinned Transformers environment](../vlm_inputs/README.md#environment)
with batched left padding, the model's processor, and its tokenizer and chat
template to resolve end-of-turn tokens. M2, M3 and M4 use the model's chat
template, stopping and decoding through the renderer and engine used by
`LLM.chat` in vLLM 0.34.0. Install vLLM in a separate environment. The video URL loader passes the evaluator's
sampled RGB frames and source time indices to vLLM losslessly with frame
sampling disabled.

Populate the Hub cache on the GPU host with the pinned snapshots. The
evaluator uses one CUDA device and BF16 weights. Default decoding is greedy
and vLLM receives `temperature=0`. On meiji-ia, use an
[exclusive LSF GPU job](../../../../.agents/skills/tennis-meiji-ia/references/jobs.md).

vLLM fills each slot as soon as a request finishes. Frame decoding and the
multimodal renderer prepare upcoming inputs while the engine generates.
`--batch-size` sets `max_num_seqs`, and `--max-num-batched-tokens` sets the
scheduler's token budget. CUDA graph capture, prefix caching and chunked
prefill are enabled. `--mtp-tokens` enables speculative decoding on the
pinned M4 base model for measurement.

The Transformers backend prepares one batch of frames and CPU tensors ahead
while the current batch runs on the GPU. It emits completions in input order.

```bash
python -m src.tasks.event_vlm.evaluation run \
  --dataset "$val_root/event-vlm-sft-v1" --inputs "$val_root" \
  --sha256 "$val_manifest_sha256" --model M2 --cache "$hf_cache" \
  --batch-size 4 --output "$output"
```

`--checkpoint` accepts a local directory with full Hugging Face weights,
including merged weights. Merge PEFT adapters into the full weights before
evaluation. M3 requires vLLM after repetitive output was observed with
Transformers. The model family selects the pinned tokenizer, processor and
chat template.

The defaults are 8 fps, 1 s on either side, 640×360, cam0 for tennis and
cam0 then cam3 for soft tennis. Use `--fps`, `--before-s`, `--after-s`,
`--size 640x360`, `--views soft_tennis=cam3,cam0` and `--show-upstream-kind` to
override them. `--views cam0` applies to both sports. A JSON `--config` can
specify `fps` as `[numerator, denominator]`, `before_s`, `after_s`, `size` as
`[width, height]`, `tennis_views`, `soft_tennis_views` and `show_upstream_kind`.
Explicit flags override the file. The default output and total token budgets
are 1,024 and 8,192. `--limit` selects a fixed subset ranked by candidate ID hash,
with the first example from each source placed at the front.

M4 on vLLM additionally accepts `--enable-thinking`, which selects the thinking chat
template and sampling parameters from the pinned `generation_config.json`.
This mode defaults to 16,384 generated tokens, a 32,768-token context, and
`--seed 0`. It produces one sample per candidate. For vLLM, the per-request
seed is the first 63 bits of the SHA-256 of the UTF-8 decimal base seed,
a NUL byte, and the candidate ID. It is recorded with the prediction.

To compare two compatible runs on the same 64 candidates, use the saved
outputs. The report includes throughput, exact text agreement and agreement
on the strict scored outcome. The latter counts equal parse failures or
equal invalid-label outcomes and uses a 95% threshold.

```bash
python -m src.tasks.event_vlm.evaluation compare \
  --reference "$transformers/raw.jsonl" --optimized "$vllm/raw.jsonl" \
  --output "$parity_report"
```

## Saved output and scoring

`raw.jsonl` preserves decoded generation text, finish reason, stop token ID,
reference labels, input pins, generation settings and token counts.
Each completed request is flushed immediately. After interruption, repeat
the same command with `--resume`. The evaluator checks the saved run request
and the model files' SHA-256 before recovering records. The digest covers the
weights and configuration files of the pinned snapshot and any supplied
checkpoint. Pinned Hub weight links use their content-addressed LFS blob IDs.
Resume requires a matching digest, then continues with the remaining candidates.
The metrics use the original candidate order.
Thinking mode also stores the reasoning text, final answer and reasoning
token count. The inference backend slices the tokens at the thinking-end ID
and saves both decoded parts along with that ID. Rescoring reads the saved final
answer. For older records with an ambiguous boundary and no token ID, it raises
an error. It reports `truncated` when the token limit ends an unfinished thought.
Visual tokens count the placeholders filled by the video encoder. Generation
counts include a returned stop token. Shared engine time is apportioned to
active requests. Preparation wait counts the delay while generation waits for
inputs. Preparation work includes overlapping frame extraction and processing.
The sampled device peak is reported in MiB.
For vLLM, the peak includes the KV-cache reservation. The vLLM startup log
reports loaded model memory and the KV-cache allocation in GiB.
If the memory query fails after a retry, evaluation continues and the
affected peak measurements are null with the reason recorded.
`run.json` includes effective stop IDs, generation parameters, load time,
wall time and wall-clock throughput for the invocation. `SHA256SUMS`
records artifact hashes.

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
python -m src.tasks.event_vlm.evaluation pack-val \
  --data-root "$source_data_root" --release-sha256 "$release_sha256" \
  --archive "$archive" > "$receipt"
python -m src.tasks.event_vlm.evaluation unpack-val \
  --archive "$archive" --destination "$val_root" \
  --archive-sha256 "$archive_sha256" --manifest-sha256 "$val_manifest_sha256"
```
