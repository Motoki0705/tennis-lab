# VLM input preparation

The input utility loads the four checkpoints specified in #2750 at fixed Hub
revisions. `MODEL_SPECS` lists their repository IDs and revisions.

## Environment

From the repository root, install the processor dependencies into the experiment
output directory. The shared `.venv` supplies PyTorch and torchvision.

```bash
probe="$PWD/outputs/event_vlm/input_probe"
uv pip install --target "$probe/overlay" --python .venv/bin/python \
  -r src/tasks/event_vlm/vlm_inputs/requirements.txt
export PYTHONPATH="$probe/overlay${PYTHONPATH:+:$PYTHONPATH}"
export HF_MODULES_CACHE="$probe/modules"
export TENNIS_VLM_HUB_CACHE="$probe/hub"
```

Populate the cache for all four models before running the integration test.
The download allowlist covers tokenizer, template, config, and processor files.
M1 and M3 load the custom processor code from their pinned snapshots. The
default `local_files_only=True` reads the prepared cache.

To exercise the M5 evaluation and SFT prompt contract, load `"M5"` in a CPU
environment with `tiktoken` and `xgrammar`. This loads the pinned Qwen4
processor and tokenizer without model weights. The processor expands media in
the native chat token sequence.

```bash
.venv/bin/python - <<'PY'
import os
from pathlib import Path

from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS, load_inputs

for model in MODEL_SPECS:
    load_inputs(model, cache_dir=Path(os.environ["TENNIS_VLM_HUB_CACHE"]), local_files_only=False)
PY
```

## SFT chat and token counts

```python
from pathlib import Path

from src.tasks.event_vlm.vlm_inputs import VideoFrames, load_inputs

inputs = load_inputs("M2", cache_dir=Path("outputs/event_vlm/input_probe/hub"))
messages = [
    {
        "role": "user",
        "content": [
            {"type": "video"},
            {"type": "text", "text": "Classify the event near the midpoint."},
        ],
    }
]
batch = inputs.encode_chat(
    messages,
    videos=[VideoFrames(rgb_frames, fps=4.0)],
    assistant_text='{"kind":"shot","subtype":"serve_overhead"}',
)
counts = inputs.count_tokens(batch)
```

`rgb_frames` is a `uint8` NumPy array of shape `[T, H, W, 3]`. For a window
sampled on the source time base, pass its source FPS and the selected frame
indices relative to the window start. For several views, put one video item
per payload in matching order. Image items take decoded PIL images. Prepare
and order the frames before calling this utility.

Omit `assistant_text` to encode the generation prompt. With a final answer,
`labels` supervises the final assistant text and its end-of-turn token. The
system, user, earlier turns, media, assistant role prefix, and trailing newline
receive `-100`. The template uses the non-thinking prefix. Encode the teacher's
reasoning as ordinary answer text, for example a field in the target JSON. If
a tokenizer merges across an answer boundary or the template alters the
answer, encoding raises an error.

`total_tokens` includes the whole chat and `visual_tokens` counts the tokens
filled by vision embeddings. Count timestamps and vision delimiters in the
total. OneVision puts video-frame embeddings in the image token slots. Its
adapter accepts a sequence of images or a sequence of videos per chat.
Check the total and expected output against `inputs.context_length` when choosing
an input budget.

## CPT text

`inputs.encode_document(text)` tokenizes one raw document and appends its
checkpoint's text EOS ID. Concatenate the resulting lists to pack documents.
The EOS marks a boundary in the token stream. If a trainer requires separate
attention by document, use the document lengths to construct the attention
mask. M1, M2, and M4 share one ID for text EOS and padding, so use actual padding
positions when masking the loss.

## Tests

The unit tests exercise token accounting and document boundaries. The local
integration test requires all four cached revisions and the camera 0 video for
clip 000 in `data/tennis_multiview/matches/match_001`. It encodes a real window with
each official processor and checks the final labels and two raw CPT documents.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
  .venv/bin/python -m pytest -n 0 --no-cov \
  tests/unit/tasks/event_vlm/vlm_inputs tests/integration/tasks/event_vlm
```
