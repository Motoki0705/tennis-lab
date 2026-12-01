正式レビューの指摘を修正し、同じブランチ `codex/parent-2891-issue-3047-primary` にpushしました。完全HEADは `68890bee7f0266e6da8b69fa04b6f4554e5ec6f3` です。 [Ready PR #3052](https://github.com/Motoki0705/tennis-lab/pull/3052)

`jst_today` と AutoDream の開始・完了時刻は、UTCオフセットがない日時を変換前に `ValueError` で拒否します。`TZ=UTC` と `TZ=Asia/Tokyo` の両方で境界・拒否テスト11件が通過し、同じ瞬間から同じJST日付を得ることを確認しました。関連pytest 467件とpre-commitも通過しました。

新HEADのCIは開始待ちです。結果の確認は親のレビュー進行に引き渡します。 [CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/46561019710)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}