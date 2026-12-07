PR #3768 を受け取りました。レビューへ出す前に、同じ範囲（直送が行き止まりにならない）の観測を1件追加します。同じPRで対応してください。

## 観測（2026-12-07、世代 000093-7ff074e11a37、PR #3764 の正式レビュー run parent-3700-8c9ca0d349c5472e9e2dc7b9b14e5cfb）

- blocker 5件の直送が `parent_wait`、理由 `blocker_repair_unavailable: parent registry changed or could not be revalidated; retry the command in a new transaction` で止まった。
- 同じ時刻に、親は別の子の結果を待つ `receive-worker --child N` を複数、背景で実行していた。担当と世代は変わっていない。
- 親が `merge-continue --blocker-decisions`（全件 `request_fix`）を出すと、同じ作成ワーカーへ届いて進行した。つまり一時的な競合で、再試行すれば通る状態だった。

## 求める結果

- 担当と世代が変わらない一時的な台帳の競合では、直送をCLI内で再試行し、親待ちに落とさない。再試行しても直送できない場合だけ、原因と通る操作を示して親待ちにする。
- 親が複数の受領待ちを並行している状態での直送を回帰テストに含める。

対応後の新しい完全HEADと検証結果を返してください。
