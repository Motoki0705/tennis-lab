正式レビューの major 5件を修正し、[PR #3380](https://github.com/Motoki0705/tennis-lab/pull/3380) に push しました。完全 HEAD は `073f9798dd9473787cae63ac041c700c43945942` です。PR 本文に各指摘への対応と検証結果を追記しました。

- `ExecStopPost` と親 CLI が同じ回収判定を使い、どちらが先でも同じ終端と結果 ID に収束することを確認しました。
- 起動前の容量拒否では、該当する予約とイベント消費だけを一度差し戻します。
- 旧形式の通知も、未送信の証拠があれば同じ ID で再配送します。送信結果が不明な通知は未対応に残します。
- 自動 ack は照会時の担当世代を照合し、同一セッションへの引継ぎでも旧世代からの更新を防ぎます。
- 自動再開の枠待ちは `successor_resuming` と表示します。枠解放後に終了値0と単一の JSON を返すことを確認しました。

回帰テスト51件、push 前の規約テスト191件、pre-commit が通過しました。新 HEAD の PR CI は起動済みです。Claude・Codex の実会話での配送と実ホスト再起動は未検証です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}