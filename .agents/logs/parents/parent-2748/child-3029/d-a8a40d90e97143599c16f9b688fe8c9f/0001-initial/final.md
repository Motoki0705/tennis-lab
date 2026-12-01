#3029 の事前登録と実装を push し、固定 train 47本・val 11本の CPU 比較を起動しました。事前登録では、2D受理の欠落を最初に失敗した工程へ一度だけ割り当て、視点間の候補選択は5条件に固定しました。ジョブは C7・C9 の記録、固定校正、検出器の重み、現行と score-020 の軌道の SHA-256 照合を通過しています。[事前登録](https://github.com/Motoki0705/tennis-lab/blob/6034fd946f3e913720632104e1817e495db57a24/knowledge/runs/run-i3029-ball-acceptance-multiview/evaluation-plan.md)

- **欠落の切り分けと候補比較**は実行中です。工程別の件数、比較表、採否、knowledge の結果記録はジョブの完了後に確定します。
- **実装の検証**は pytest 68件（新規6件）、Ruff、mypy、pre-commit、knowledge 検査を通過しました。実装と記録のブランチ CI を起動済みです。PR は未作成です。[実装 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46523746490) · [記録 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46523969502)
- **GPU 使用は0秒**です。test の採点と C6 の9窓の再評価は、train/val で適格な候補が出た場合に進みます。

| ブランチ | HEAD |
|---|---|
| `codex/parent-2748-issue-3029-primary` | `3acd71577239ea272525f0980337ed3fffe0d812` |
| `codex/parent-2748-issue-3029-record` | `fcd13aeb054be79e92c15278f2d37a97b46cf054` |

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T220709Z_2822f92810fb_i3029-train-val-v1"]}}