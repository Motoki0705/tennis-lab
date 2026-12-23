# Session id — Claude Code

Claude Code exports its session id to every command it runs:

```bash
echo "$CLAUDE_CODE_SESSION_ID"     # e.g. d22b7d68-7d91-4a6f-862d-434085e5d2d9
```

It is the name of the transcript,
`~/.claude/projects/<cwd-with-slashes-as-dashes>/<session-id>.jsonl`. Several
sessions work on this repository at the same time, so do not take the newest
transcript for your own.

Subagents of the Agent tool run in the same session and see the same id. They do
not add jobs: they return the specification, and the conversation that owns the
work [adds it](../SKILL.md#reserving-a-place-in-the-queue).

```bash
Q=.agents/skills/training-queue/scripts/training_queue.sh
bash "$Q" add "python -m src.tasks.plcs.scripts.train model=... loss=... data=..." \
    --name i525_asym --provider claude --session "$CLAUDE_CODE_SESSION_ID" --issue 525
```
