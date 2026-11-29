正式レビューの major 2件を修正し、[PR #2835](https://github.com/Motoki0705/tennis-lab/pull/2835) に push しました。

- WASB と tracklet DP が記録した再捕捉境界で LOESS の区間を分け、境界を v5 に保存してレビュー動画にも表示します。実 PTS と欠測フレーム数の上限をそれぞれ超える4ケースで、境界前後の座標が x=100 px と x=500 px に一致することを確認しました。[修正 `900572356`](https://github.com/Motoki0705/tennis-lab/commit/9005723565bff5ab8f40c83299cdb971f4ccdafc)
- orchestrator と scene join provenance の接続テスト2件を v5 に更新しました。既存の下流接続・軸・座標の検証も通過しました。[修正 `5df76d30b`](https://github.com/Motoki0705/tennis-lab/commit/5df76d30bdf35d3ae3172e20258d69ad6ebd28b8)

`main` の設定モジュール移動に伴う競合を解消しました。ブランチは `codex/parent-2741-issue-2830-primary`、最終 HEAD は `b270379540fab76172327d9d84c31af1593d3479` です。

統合前の関連テスト88件、最終 HEAD の重点テスト11件、Ruff・mypy の pre-commit が通過しました。`clip_037` の4視点では、`current` の観測マスク・座標・confidence・全平滑化診断が保存済み v4 と配列単位で一致しました。[PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46226690690) は確認時点で待機中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}