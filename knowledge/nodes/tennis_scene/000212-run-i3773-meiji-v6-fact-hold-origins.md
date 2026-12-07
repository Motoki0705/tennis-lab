---
id: run-i3773-meiji-v6-fact-hold-origins
type: run
task: tennis_scene
sequence: 212
recorded_at: '2026-12-08'
title: 明治 V6 の事実保留の由来と既存判定の一致
issue: 3773
provider: codex
date: '2026-12-08'
status: done
summary_impact: none
config: {"manifest_sha256": "24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955", "terminal_gt_sha256": "3fec98d7a49e0edf210e150301591d6e222fc931be975e03e670e9644b3742a5", "scored_splits": ["train", "val"], "modes": ["reviewed_sequence", "auto"]}
metrics: {"held": {"auto": 3104, "reviewed_sequence": 1246}, "available": {"auto": 3104, "reviewed_sequence": 1246}, "missing": {"auto": 0, "reviewed_sequence": 0}, "confirmed": {"auto": 3757, "reviewed_sequence": 7260}, "strict_cells": {"auto": 3304, "reviewed_sequence": 3412}, "policy_groups": {"auto": 66, "reviewed_sequence": 79}}
artifacts:
  run_dir: knowledge/runs/run-i3773-meiji-v6-fact-hold-origins
  report: knowledge/runs/run-i3773-meiji-v6-fact-hold-origins/README.md
  comparison: knowledge/runs/run-i3773-meiji-v6-fact-hold-origins/comparison.json
  receipts: knowledge/runs/run-i3773-meiji-v6-fact-hold-origins/receipts.json
repro:
  commit: fd9c8b483f2e963376cc9ccee5808c4e9b25e7d9
  command: 'bash "$RUN_DIR/repro.sh"'
parents:
- run-i3718-meiji-v6-fact-hold-audit
- run-i3737-meiji-v6-fact-hold-policy
- run-i3754-meiji-v6-ledger-qa
- run-i3752-meiji-v6-statistics-readings
relations: []
papers: []
tags:
- meiji_4cam
- analytics
- fact-ledger
---

## 考察 / Findings

明治 V6 の reviewed_sequence と Auto で保留 4,350 件を観測し、4,350 件で由来をたどれた。原因ごとの独立比較は train と val に限り、test は件数を集計した。厳格統計 6,716 セル、確定件数と方針群の一致を確認した。台帳の説明欄と監査の追加を評価した結果として、統計と方針に関するサマリーの判断を維持する。 [比較方法と結果](../../runs/run-i3773-meiji-v6-fact-hold-origins/README.md)
