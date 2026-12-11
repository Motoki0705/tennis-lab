---
name: knowledge-control
description: Record experiment results (training queue, Colab, logs, manual runs) and related papers in knowledge/, keep summary.md and the deployed-checkpoint registry current, and query prior evidence to plan experiments. Use after a training or evaluation run finishes, before deleting checkpoints or prediction arrays, when a pipeline checkpoint changes, and before proposing a new experiment.
---

# Knowledge Control

Use the relevant route below. Consult the storage references for
[nodes, names, registries and summary](../../../knowledge/docs/format.md),
[Reading library and citation documents](../../../knowledge/docs/papers-and-citations.md), and
[run artifacts, deletions and validation](../../../knowledge/docs/artifacts-and-maintenance.md).
Run the commands from the active checkout root with these variables:

<!-- example:setup -->
```bash
PY=.venv/bin/python
SKILL=.agents/skills/knowledge-control/scripts
```

## Plan an experiment

Read [summary.md](../../../knowledge/summary.md) for the current judgement of each
task. Then narrow the evidence with `kg_query.py` instead of reading whole task
directories; every subcommand accepts `--json`:

<!-- example:query -->
```bash
$PY "$SKILL/kg_query.py" find --task "$TASK" --since 2020-01-01
$PY "$SKILL/kg_query.py" show "$RUN_ID"
$PY "$SKILL/kg_query.py" metrics --task "$TASK"
```

`metrics --key K` tabulates values for comparison, `deployments` lists what the
standard pipeline runs and why, and `tasks` maps topics to modules. Propose what
changes, cite node/paper IDs, and state which observation would test the
hypothesis. Keep evaluation split, seed, and budget differences explicit.
A new research topic needs one entry in the [task registry](../../../knowledge/registry/tasks.yaml)
before its first node; retired topics take no new nodes.

## Look up literature

Before searching externally, query the [reading library](../reading-library/SKILL.md#以前の論文を探す)
for the topic, task or related records. Read the matching cards and relevant notes and use their
source and external IDs to identify papers already known. Look for the evidence still needed.
Use the [conversation registration procedure](../reading-library/SKILL.md#論文やメモを登録する)
when the user requests a reading record or a note.

## Record or correct evidence

For queue runs, Colab jobs, meiji-ia runs, historical logs, manual runs/groups, and papers, use
[record.md](references/record.md). It contains the commands and evidence guidance.
Run/group documents are drafts: fill findings before validation. Paper registration records a primary source, bibliographic IDs and an AI-written
summary. Add an adoption reason when the paper supports a specific task. Citation exploration stays separate until explicit
adoption; the shared contract/API and commands are linked from record.md.
One run belongs to one task; link other nodes and papers by ID, with relation
types from the [relation registry](../../../knowledge/registry/relations.yaml).
Edit an existing node directly for corrections; `--force` replaces its content.
Commit the allocator `.sequence` with new nodes and retain it after deletion.

Apply the [run storage policy](../../../knowledge/docs/artifacts-and-maintenance.md#run成果物の保存基準)
before promoting evidence. For approved deletions, write the versioned manifest
and update artifact and body links as described in the
[deletion record specification](../../../knowledge/docs/artifacts-and-maintenance.md#削除した成果物の記録).

Write Japanese findings that separate observations from hypotheses, explain the
comparison and its limits, and motivate the next experiment. Unknown evidence may
remain absent; never invent metrics, dates, sources, or issue numbers to pass CI.
The CI checks structure and unfinished scaffolds, not the truth of research claims.

## Complete a knowledge change

Every node you add, and every node whose `status` you change, declares
`summary_impact` after you compare it with that task's section of
[summary.md](../../../knowledge/summary.md):

- `updated`: the current judgement changed (adopted configuration, baseline,
  open problem, or next experiment). Rewrite that section in the same change.
  Replace outdated statements instead of appending dated entries, and link the
  supporting nodes.
- `none`: the judgement stands. Say in the node how it relates to the current
  judgement; summary.md stays untouched.

When a tracked pipeline config selects a different checkpoint, update
[deployments.yaml](../../../knowledge/registry/deployments.yaml) with its evidence
and the summary in the same change. Include failed and negative results. Do not
copy every metric into the summary or treat a best score as a deployment. Keep
summary.md within its character budget by moving settled history into group nodes.

Then validate against the merge target, usually `origin/main` after `git fetch`:

<!-- example:review -->
```bash
$PY "$SKILL/kg_validate.py" --check-summary --base-ref "$BASE_REF"
```

Fix all ERRORs. Use the branch comparison for the
[validation rules](../../../knowledge/docs/artifacts-and-maintenance.md#検証)
that depend on the base, including verifying deletion records against Git blobs
before approving a deletion.
