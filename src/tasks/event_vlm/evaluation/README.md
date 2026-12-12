# Event VLM validation

Run the A1 classification question on `event-vlm-sft-v1` with the five pinned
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
pinned M4 and M5 base models for measurement.

M5 (`Qwen/Qwen4-35B-A3B`) uses the separate Qwen4 vLLM runtime from
[vLLM #71659](https://github.com/vllm-project/vllm/pull/71659). Its runner
selects the native `qwen4` tokenizer and renderer with `trust_remote_code`,
BF16 weights and KV cache, and CPU Engram storage for the n-gram table.
The pinned Hub snapshot must be present in the GPU host cache.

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

M2 and M4 on vLLM accept `--enable-thinking`, which selects the thinking chat
template. M4 uses `xhigh` and the sampling parameters from its pinned
`generation_config.json`. M2 uses its template's default thinking behavior and
the [pinned model card's general thinking settings](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/README.md).
The evaluator passes `temperature=1.0`, `top_p=0.95`, `top_k=20`,
`presence_penalty=1.5`, `min_p=0.0` and `repetition_penalty=1.0` to
vLLM and records the source under `generation.sampling_source`.
Thinking defaults to 65,536 generated tokens, a 73,728-token context,
8 concurrent requests on M2 and 32 on M4, a batched token budget of 8,192,
and `--seed 0`, with MTP disabled. The default context reserves 8,192 tokens for
the expanded prompt. The runner checks the prompt after video expansion and
raises an error before submitting a request if the context cannot fit the
full requested generation budget. Use `--max-length` to raise the context
limit for longer inputs. It produces one sample per candidate. For vLLM, the per-request
seed is the first 63 bits of the SHA-256 of the UTF-8 decimal base seed,
a NUL byte, and the candidate ID. It is recorded with the prediction.

M5 uses the same greedy defaults and candidate seed derivation. Its thinking
mode specifies `reasoning_effort="xhigh"`, reads the sampling values from its
pinned generation config, and defaults to 65,536 generated tokens with a
69,632-token context and one concurrent request. It requires at least 65,536
tokens for generation on every request. The same check after video expansion
reserves the full generation budget, leaving at most 4,096 prompt tokens with
the defaults. The native tokenizer must agree with the `qwen4`
reasoning parser on a single explicit thinking-end ID. The evaluator saves
that ID, the native stop IDs and the effective settings in `run.json`.

For M2 thinking and the native Qwen4 path, the initialized engine must report
enough GPU KV cache tokens for `--batch-size` multiplied by `--max-length`. The evaluator
records the group-aware capacity and required tokens in `run.json` under
`runtime.kv_cache_budget`, and rejects a shortfall before submitting requests.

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

`--answer-format free` uses the A1 question as written. `--answer-format clarified`
appends the following instruction to the same question.

> Output exactly one JSON object with the keys status, kind, and subtype. Output only the object.

`--answer-format tool_call` keeps the A1 question and offers the shared
[`submit_contact`](../contact_tool.py) tool. Its three fields are required.
`status` is a string and `kind` and `subtype` are strings or null. The strict
scorer checks the label values after decoding the call.

On M2–M4, the offline vLLM runner uses the same `qwen3_coder` named-call
structural tag as Chat Completions. The request selects `submit_contact` by
name with `strict: true` and `parallel_tool_calls: false`. XGrammar applies
the tag through `SamplingParams.structured_outputs`. This path shares the
video renderer, prefetch and continuous batching with free generation. In
M2 and M4 thinking mode `qwen3` activates the mask at `</think>`. The packaged
parser plugin removes the implicit end on `<tool_call>` in vLLM 0.34.0.
The grammar then requires the pinned template's two-newline token (ID 271)
before the XML call. In non-thinking mode the template includes its
separator in the prompt, and generation begins with the XML call.

For the full M4 val tool-call evaluation, use `--model M4 --answer-format tool_call`
with the dataset and output arguments shown above. The non-thinking defaults
are 8 concurrent requests, a batched token budget of 16,384, and 1,024 generated
tokens. Add `--enable-thinking` to use the thinking defaults described above.

M5 uses the native `qwen4` parser with the same named XML call. In thinking
mode the pinned native encoder places `<tool_call>` (ID 248058) immediately
after `</think>` (ID 248069). The evaluator checks that adjacency against the
pinned tokenizer and requires `<tool_call>` as the first token when the mask
activates. The shared SFT adapter uses the native encoder's IDs for the
supervised tool call.

M1 retains the OneVision video template. Its native template ignores `tools`,
so the evaluator renders the system tool definition and call format with
the fixed [Qwen3.5 template](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/chat_template.jinja).
Install Outlines in the M1 inference environment. Its batched logits mask
applies the same XML structure with the named function and all three arguments.

```bash
python -m pip install 'outlines==1.3.3'
```

`raw.jsonl` preserves decoded generation text, finish reason, stop token ID,
reference labels, input pins, generation settings and token counts.
Each completed request is flushed immediately. After interruption, repeat
the same command with `--resume`. The evaluator checks the saved run request
and the model files' SHA-256 before recovering records. The digest covers the
weights and configuration files of the pinned snapshot and any supplied
checkpoint. For M1–M4, pinned Hub weight links use their content-addressed LFS
blob IDs. For M5, the evaluator hashes the snapshot contents on each
invocation, including the shards containing the CPU-offloaded Engram table.
Resume requires a matching digest for every answer format and continues with
the remaining candidates. Thinking tool calls also pin the model's answer
prefix in the run request so that every row uses the same grammar.

Before generating, the evaluator saves `runtime_identity` in
`run_request.json` and `run.json`. It includes the library versions used for
decoding, effective sampling parameters, stop and thinking-end IDs, the
structured-output configuration digest, the batch and context limits, and
the candidate seed digest for sampled runs. Keep `run_request.json` with
`raw.jsonl` when restoring a partial run. Resume checks the identity and any
saved run record before recovering a torn line or appending predictions.
For older M1–M4 runs, resume compares the runtime fields recorded in
`run.json` and pins the current values for subsequent resumes. An older M5
run with existing predictions requires enough runtime fields in `run.json`
to verify the continuation. Completed output can be rescored directly.

The metrics use the original candidate order.
Thinking mode also stores the reasoning text, final answer and reasoning
token count. The inference backend slices the tokens at the thinking-end ID
and saves both decoded parts along with that ID. Rescoring verifies that the
parts reconstruct the raw text around the delimiter before it scores the
answer. Older completed answers without a token ID require one unambiguous
delimiter and matching parts. When the token limit ends an unfinished thought,
every answer format records `truncated`.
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

For a tool call, the scorer validates the complete XML envelope and submits
the decoded argument JSON to the same scorer. The raw record preserves all
generated markup and the separate stop token ID. The result counts missing,
multiple, wrong-name and malformed calls, invalid arguments, and any
disagreement with the native vLLM parser. Tool token-limit counts identify
unfinished reasoning, the boundary before the call, an incomplete call
envelope or argument list, and a complete call that reached the limit.
`run.json` records the decoding constraint and loading and wall times.

Use the same `--limit 64` and matching model, inputs, visual tokens, and
generation settings when comparing answer formats. When both runs record
model file digests, the digests must match. The comparison includes strict
metrics, candidate-level outcomes, and outcome transitions by origin and
overall. Use both `run.json` files for startup and wall-clock speed.

```bash
python -m src.tasks.event_vlm.evaluation compare --answer-formats \
  --reference "$free/raw.jsonl" --optimized "$tool/raw.jsonl" \
  --output "$comparison"
```

## RL readiness generation

To sample multiple completions under the GRPO rollout conditions, use
[`rl_readiness generate`](../rl_readiness/GENERATION.md). The generator writes
token IDs and termination metadata for the fixed A1 and DB QA validation sets.

## RL val comparison at 5120 tokens

The meiji-ia workload uses the pinned M2 thinking template and `presence_penalty=0`
on all 848 A1 candidates and 419 DB QA questions. A1 `evaluation rl-val` uses the
inputs, decoding and scoring of the `pass-at-k` evaluator from #4018. DB QA
runs `eval-vllm`. [#4018 evaluation record](https://github.com/Motoki0705/tennis-lab/issues/4018)
Greedy uses one sample at T=0. Sampled decoding uses n=8, T=0.7, top_p=0.8, top_k=20,
and seed 0. Both modes request 5,120 output tokens in the 11,920-token context
used by the #4451 RL rollout. Before submitting, verify every expanded prompt
fits in the remaining 6,800 tokens. [CPU prompt budget check](../rl_readiness/README.md#rl-前後の-5120-tok-評価)

Set `checkpoint` to the merged RL checkpoint directory and obtain `checkpoint_sha256`
using the [merged checkpoint procedure](#merged-checkpoints). Submit each task and
mode on meiji-ia using the same evaluator commit and the same input pins.
Check GPU availability and the queue before submitting.
[LSF submission procedure](../../../../.agents/skills/tennis-meiji-ia/references/jobs.md#投入)

```bash
scripts=.agents/skills/tennis-meiji-ia/scripts/remote
workload=src/tasks/event_vlm/evaluation/meiji_ia_rl_val.sh
for task in a1 db-qa; do
  for mode in greedy sampled; do
    bash "$scripts/submit.sh" --session "$session" --issue "$issue" --provider codex \
      --commit "$commit" --cpus 1 --mem 64G \
      --outputs "outputs/event_vlm/eval/$experiment/$task-$mode" \
      -- bash "$scripts/run_with_outputs.sh" bash "$workload" \
        "$task" "$mode" "$checkpoint" "$checkpoint_sha256"
  done
done
```

The workload verifies the A1 release manifest and the DB QA val JSONL and v1 video
bundle against the [fixed input pins](../rl_readiness/val_manifest.json).
Compare the A1 summaries' `dataset_sha256`, `inputs`, `sampling`, `batch_size` and
`engine`. For DB QA, compare `val_jsonl_sha256`, `bundle_sha256`,
`enable_thinking`, `sampling` and batch and context limits. Confirm the counts
above and the checkpoint identities in the summaries.

A1 reports kind and subtype on resolved references and exact match on all
references. DB QA uses the existing typed scorer. For sampled runs, both paths
report pass@1, majority vote and pass@8. Voting uses valid parsed answers and
breaks ties by the first sample in generation order. Each `summary.json` includes
`generation_diagnostics` with the truncation rate and a token-count distribution.
The raw samples retain finish reasons and returned token counts. Reproduce the
pilot from the same weights with the [RL readiness commands](../rl_readiness/README.md#rl-前後の-5120-tok-評価).

## Merged checkpoints

RL readiness generation and [DB QA `eval-vllm`](../db_qa/README.md#混合-sft-と-vllm-評価の映像バンドル)
verify the pinned base model and revision in `merged_checkpoint.json`. Create
full weights with [merge-adapter](../sft/training/README.md#evaluate-epoch-checkpoints).
For legacy merged weights, pass `--expected-model-files-sha256` with the digest
computed from a trusted copy. It covers the relative paths and SHA-256s of all
non-hidden files in the checkpoint directory.

```bash
.venv/bin/python -c 'from pathlib import Path; from sys import argv; from src.tasks.event_vlm.evaluation.model_files import directory_files_sha256; print(directory_files_sha256(Path(argv[1])))' "$trusted_legacy_checkpoint"
```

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
