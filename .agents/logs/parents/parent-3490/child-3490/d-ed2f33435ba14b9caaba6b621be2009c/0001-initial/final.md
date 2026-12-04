#3490 の2件を `codex/parent-3490-issue-3490-primary` で別コミットにしました。

- **開始保留** `1e1cbe2f8fa4ac075061ff43324b06caa7ab7cfa`。C20 の誤確定は69点中3件から0件になりました。`clip_029`、`clip_034`、`clip_048` は開始時刻が `null` で、`point_start_unresolved` が残っています。無介入の C18 主条件は実行情報を除いて差分0件でした。
- **メモリ** `3380b83b303e6e908d44f5c5154cc32ae22e89a6`。`E4-5-s43` の統計入力を一括で JSON 化した際に最大 RSS が 3,675,608 KiB に達し、その最大値を参照した次条件の DP が停止しました。JSON のハッシュを逐次計算する修正で、回帰テストの追加割り当ては 6,649,767 B から 109,245 B に減り、SHA-256 は一致しました。

関連 pytest と両コミットの pre-commit は通過しました。修正後の C23 の出力照合、同一条件10回の現在 RSS、push 前の規約テストは独立ジョブで実行中です。統計の照合では、実行 HEAD に依存する `generation` だけを揃えて JSON 全体の SHA-256 を比較します。PR は結果確認後に作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T092722Z_95554c06ca44_i3490-c23-parity-after","20261204T092722Z_582f46925ae8_i3490-c23-rss-ten","20261204T093010Z_5d47acb57a62_i3490-prepush"]}}