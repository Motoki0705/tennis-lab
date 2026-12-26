# Session id — Codex CLI

Codex exports its thread id to every command it runs:

```bash
echo "$CODEX_THREAD_ID"            # e.g. 019ed...-...
```

```bash
Q=.agents/skills/training-queue/scripts/training_queue.sh
bash "$Q" add "python -m src.tasks.plcs.scripts.train model=... loss=... data=..." \
    --name i525_param --provider codex --session "$CODEX_THREAD_ID" --issue 525
```

Outside the session, the first event of `codex exec --json` carries the same id:

```bash
codex exec --json "DO THE TASK" | tee codex.jsonl
head -1 codex.jsonl                # {"type":"thread.started","thread_id":"019ed...-..."}
```
