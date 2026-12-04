# M4 label-only supervised fine-tuning

The trainer uses all 3,349 train rows of `event-vlm-sft-v1`. The input plans
come from `prepare_chat` and the fixed video processor from `ModelAdapter`.
The current JSON chat is available for throughput and resume measurements.
Full training requires the shared `submit_contact` rendering for evaluation
and SFT. Its assistant tool call and turn-end token supply the causal loss.
Selecting the corresponding hidden positions before the vocabulary projection
reduces memory use with M4's 248,320-token vocabulary. A micro-batch right-pads separate
sequences and preserves the order of their video tensors. Examples of similar
length share a micro-batch within the same optimizer update. The frozen
vision encoder and merger run under `no_grad`.

[m4-a1.json](m4-a1.json) sets rank 16, alpha 32, dropout 0.05, AdamW at
`1e-4`, 3% warmup, cosine decay, three epochs, and seed 0. Each optimizer
update averages the supervised tokens of up to 16 examples and clips the
gradient norm to 1.0. LoRA covers linears in the language model's full attention,
linear attention, and MLPs. The vision encoder, its merger, and the language
output head are frozen. Begin with BF16. The `--precision nf4` option uses a
4-bit NF4 language backbone with BF16 computation and keeps the visual module
and output head out of quantization.

## Train inputs

Create the archive on the source host. It contains a train-only manifest
projection, the pinned examples, and the referenced Web and Meiji windows.
The packer checks each file against the release SHA-256 before adding it.

```bash
module=src.tasks.event_vlm.sft
bundle=outputs/event_vlm/sft/m4-a1/train-input
.venv/bin/python -m "$module" pack-train --inputs data/event_vlm --output "$bundle"
```

The Drive input is `data/event_vlm/event-vlm-sft-v1-train-v1`.
`bundle/receipt.json` records the tar and projected manifest digests.
`files.json` is the Drive sidecar for `bundle/`. On meiji-ia, verify the sidecar
against the placement receipt in #3445. Use it with `download-tree
--expected-manifest` to stage the input in
`$TENNIS_MEIJI_IA_ROOT/inputs/train-bundle`. Follow the [Drive verification
procedure](../../../../../.agents/skills/tennis-drive/references/commands.md#閉じたdirectoryの一括取得照合)
and unpack the archive under the same private root.

```bash
python -m "$module" unpack-train \
    --archive "$TENNIS_MEIJI_IA_ROOT/inputs/train-bundle/train.tar" \
    --archive-sha256 "$archive_sha256" --manifest-sha256 "$train_manifest_sha256" \
    --output "$TENNIS_MEIJI_IA_ROOT/inputs/train"
```

Encode the staged videos in a CPU job with the pinned processor overlay on
`PYTHONPATH`. The `vision/` cache holds pixels and video grids. The `json/`
cache holds input IDs, modality IDs, attention masks and labels. Each manifest
pins the files' SHA-256 and order. The text manifest pins the vision manifest.
Training reads the pair in prefetched, pinned-memory batches.

```bash
HF_HUB_OFFLINE=1 python -m "$module" prepare-train \
    --inputs "$TENNIS_MEIJI_IA_ROOT/inputs/train" --manifest-sha256 "$train_manifest_sha256" \
    --cache "$TENNIS_MEIJI_IA_ROOT/cache/hf" --workers 4 \
    --output "$TENNIS_MEIJI_IA_ROOT/inputs/train-prepared-split"
```

For the existing combined cache, add
`--prepared-inputs "$TENNIS_MEIJI_IA_ROOT/inputs/train-prepared"
--prepared-sha256 "$combined_manifest_sha256"` to that command. It verifies
the old tensors, copies the vision tensors at their original dtype, and
checks that re-rendering the JSON text gives the original training tokens and
labels. `json/receipt.json` pins both new manifests.

When the shared tool-call renderer is available, pass it to
`prepare_text_inputs` in [prepared.py](prepared.py) for `tool_call`.
The renderer returns the prompt, supervised assistant span through turn-end,
and any trailing whitespace. Tool definitions and role prefixes belong in
the prompt. The text pass uses the existing grids and train input plans to
write `tool_call/` without loading the pixels or reopening videos.

## LSF job and checkpoint resume

Use the private `/hpc_share/$USER/train-3445` root and the [locked meiji-ia
environment](../../../../../.agents/skills/tennis-meiji-ia/references/environment.md).
Use a hard link copy of the existing M4 Hub model directory from
`/hpc_share/$USER/eval-3388/cache/hf` to this root's `cache/hf`. The runner
requests the fixed revision and loads the model and processor in offline mode.
Install the pinned processor packages and PEFT into this root's `overlay`.
PyTorch, accelerate and bitsandbytes come from the base lock.

```bash
training=src/tasks/event_vlm/sft/training
uv pip install --python "$TENNIS_MEIJI_IA_ROOT/venv/bin/python" --no-deps \
    --target "$TENNIS_MEIJI_IA_ROOT/overlay" -r src/tasks/event_vlm/vlm_inputs/requirements.txt
uv pip install --python "$TENNIS_MEIJI_IA_ROOT/venv/bin/python" --no-deps --require-hashes \
    --target "$TENNIS_MEIJI_IA_ROOT/overlay" -r "$training/peft-requirements.txt"
```

In a CPU LSF job, run `bash "$training/install_meiji_kernels.sh"` to build and
install the pinned `flash-linear-attention`, `causal-conv1d`, and FlashAttention
2 packages. The FlashAttention build uses C++20 for compatibility with the
locked PyTorch headers. Pass `flash-attn` to build that overlay separately.
The trainer records the linear kernel implementations selected by
Transformers and raises if the fast path resolves to its PyTorch reference.

Once #3388 has closed and its GPU jobs have ended, submit from the checkout at
the chosen training commit. The script uses one exclusive GPU and one LSF slot,
with `-W 720`. The trainer stops at an optimizer boundary with time reserved
for checkpoint publication, aiming for segments of at most ten hours before
LSF finalization. It targets a checkpoint every 20 minutes or sooner and
measures the save interval at optimizer boundaries. It also saves at every
epoch end and at the end of each segment.

## Throughput and resume smoke tests

Compare BF16 candidates with a fixed `--smoke-examples` count and
`--stop-after-step` on the same training commit. Start with batch 1 and full
activation checkpointing. Compare micro-batch sizes 1, 2 and 4, SDPA and
FlashAttention 2, and full, alternate-layer and disabled activation
checkpointing. The configuration always fixes the 16-example optimizer
groups. `--reference-kernels` isolates the PyTorch reference for a short
comparison. Use the measured update times after startup and the LSF GPU
telemetry to select a configuration that fits the A100. `summary.json` also
reports checkpoint time separately. The start configuration remains batch 1,
SDPA and full activation checkpointing until the GPU results are available.

```bash
commit=$(git rev-parse HEAD)
bash "$training/meiji.sh" submit "$commit" --smoke-examples 16
SFT_RESUME_OF="$previous_run_id" bash "$training/meiji.sh" submit "$commit" \
    --smoke-examples 16 --resume "$verified_checkpoint"
```

For the smoke resume comparison, use the uninterrupted run's epoch-two
checkpoint and compare the next update's loss, optimizer, scheduler, RNG and
adapter with epoch three from the uninterrupted run. For full training, set
`SFT_ANSWER_FORMAT=tool_call` and omit `--smoke-examples` after preparing the
shared tool-call text cache. Each resumed segment uses the same settings and pinned
training input. `checkpoint.json` records the optimizer boundary, cumulative
token counts, and SHA-256 for the PEFT adapter and optimizer, scheduler and
RNG state. The manifest is uploaded after those files. The wrapper records
LSF timing and device telemetry. `updates.jsonl` and `summary.json` record loss,
tokens, update time, and PyTorch's peak allocated and reserved device memory.

The epoch adapters are intended for the shared #3388 val runner. For the
agreed comparison, keep the A0 generation settings and select by overall
detailed macro-F1, using coarse accuracy to break ties.
