[PR #3380](https://github.com/Motoki0705/tennis-lab/pull/3380) の major 5件を、同じブランチの `073f9798dd9473787cae63ac041c700c43945942` で修正しました。

- `ExecStopPost` と CLI が同じ回収判定を使い、どちらが先でも同じ終端と結果 ID に収束します。
- 起動前の容量拒否を確認できた場合、該当する予約とイベント消費だけを一度差し戻します。
- 旧形式の通知も、未送信の証拠があれば同じ ID で再配送します。送信不明の通知は未対応に残ります。
- 自動 ack は照会時の担当世代を照合します。同一セッションへの引継ぎでも旧世代からの ack を防ぎます。
- 自動再開の枠待ちは `successor_resuming` と表示し、待機を継続します。

修正前に5件を再現し、新 HEAD で回帰テスト51件と pre-commit が通過しました。push 前の規約テストは実行中です。成功の受け渡し後に push し、同じ PR の本文へ検証結果を追記します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T062623Z_da902d2abb5d_3377-major-prepush"]}}