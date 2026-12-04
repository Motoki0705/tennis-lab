#3392 の実装を push し、[ready PR #3434](https://github.com/Motoki0705/tennis-lab/pull/3434) を作成しました。branch は `codex/parent-2748-issue-3392-primary`、HEAD は `498197c3cf6bbbf63cc452f4bdffc2fac9bf2600` です。

- `annotated_sequence` と Alembic `0009` を追加しました。明治 V6 の69クリップで、PostgreSQL の確定値・候補・保留を固定 C18 と照合し、差分は0件でした。統合後の test 採点1回でも、計時などを除いた C18 の出力が一致しました。
- 既存の GT・Hybrid・Auto を含む C14 の DB は、`0009` 適用後も比較 JSON の固定 SHA-256 を再現しました。C5 の31指標と C8 の32指標を再生成し、C14 との差と元フレームまでの照会例を記録しました。全件計測は `auto_link` 条件です。 [監査記録](https://github.com/Motoki0705/tennis-lab/blob/498197c3cf6bbbf63cc452f4bdffc2fac9bf2600/knowledge/runs/run-i3392-match-sequence-analytics/README.md)
- 対象テスト130件、pre-commit、push 前の規約テスト287件が成功しました。PR CI は開始済みで、結果確認は親のレビュー進行に引き継ぎます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}