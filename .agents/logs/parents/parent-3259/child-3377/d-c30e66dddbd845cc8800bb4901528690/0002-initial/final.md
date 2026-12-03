#3377 を実装し、ready PR を作成しました。[PR #3380](https://github.com/Motoki0705/tennis-lab/pull/3380)

- `wait-worker` は `--after-run` で指定した run の終了記録と、後続の未登録・予約済みを待機中に表示します。起動前からの待機も使えます。
- 終了と回収を確認できた run は、終端と通知を同時に確定します。各保存境界で中断を注入し、二度照合しても結果 ID は一件で、実行中の job や消費済みイベントは再起動されないことを確認しました。
- 接続復帰時は未送信が確認できた通知だけを現在の担当へ再配送します。送信結果が不明な通知は未対応として残ります。

ブランチは `codex/parent-3259-issue-3377-primary`、完全 HEAD は `2c888c436c7b96295b8b94ba3a0e7b0a06d49b03` です。回帰テスト59件、push 前の規約テスト191件、pre-commit が通過しました。PR CI は起動済みで、完了確認を親へ引き渡します。Claude・Codex の実会話での配送と実ホスト再起動は未検証です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}