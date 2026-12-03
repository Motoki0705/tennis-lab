#3359 の ready PR を作成しました。委任時に許可する分岐・再試行上限・停止条件・返却証拠を定め、宣言外の判断だけを親に返す手順を追加しました。関門不合格時の後段停止、例外計測の判断記録、原因調査の開始条件、ジョブ再開時の証拠照合も明文化しました。 [PR #3362](https://github.com/Motoki0705/tennis-lab/pull/3362)

- ブランチは `codex/parent-3259-issue-3359-primary`、完全HEADは `ae46aa7a8ea27595abc8aa39c17d82780af8c8c4` です。
- `agents-documentation` は123件通過しました（pytest 4.39秒）。模擬結果で再試行・停止・証拠不一致時の扱いを確認しました。コミット時の Ruff・mypy は対象ファイル0件でした。
- PR CI は実行中です。改訂後の実ジョブでの効果は未計測です。 [CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/47036165563)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}