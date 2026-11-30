実装・記録の2件を `main` 向けの ready PR として作成しました。両ブランチに最新の `origin/main` が含まれていることを確認しました。

| PR | 完全な HEAD | 検証 |
|---|---|---|
| [実装 #3034](https://github.com/Motoki0705/tennis-lab/pull/3034) | `3acd71577239ea272525f0980337ed3fffe0d812` | pytest 60件（新規5件）、Ruff、mypy 成功 |
| [記録 #3035](https://github.com/Motoki0705/tennis-lab/pull/3035) | `e18e85448db72a5fa5e9cced1112f40a5ce0c794` | knowledge ノード162、pytest 8件、Ruff、記録と再現パスの検査に成功 |

実装PRの先頭は `Closes #3029` で、記録PR #3035 を追記しました。記録PRは `Refs #3029, #3034` で始まり、実装の完全な HEAD と作成時点でマージ前だったことを記載しました。

記録PRの最終 HEAD で、保存済みの計測結果に対して次の検証を実行しました。

```bash
.venv/bin/python .agents/skills/knowledge-control/scripts/kg_validate.py --check-summary --base-ref origin/main &&
.venv/bin/python .agents/skills/knowledge-control/scripts/kg_repro_paths.py &&
bash -n knowledge/runs/run-i3029-ball-acceptance-multiview/repro.sh &&
(cd ../parent-2748-issue-3029-primary && .venv/bin/python outputs/i3029-repro-v1/verify.py) &&
cmp knowledge/runs/run-i3029-ball-acceptance-multiview/train-val-summary.json ../parent-2748-issue-3029-primary/outputs/i3029-train-val-v1/train-val-summary.json
```

終了値は **0**。823ノードと676件の再現参照を検査し、58組のフレーム別証拠と7軌道から192件の窓別集計と Auto の件数を再計算しました。再集計した JSON は PR の集計 JSON とバイト単位で一致しました。

両 PR の CI は起動済みです。完了確認は親に引き渡します。[実装 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46528660648) · [記録 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46528810293)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}