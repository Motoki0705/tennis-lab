全体試験で失敗した1件を修正し、`99075c0be63fef419a0c0eee4c1b15043a9a06dd` にコミットしました。掲示板は registry を共有ロック下で参照し、未完了の expiry journal があっても配送結果を SQLite に保存できます。registry の書込みは引き続き `registry_expiry_journal` で拒否します。

失敗していた `test_owner_changes_wait_for_send_and_then_proceed[journal]` と、共有ロックが書込みを防ぐ新しい契約試験を含め、関連 pytest 37件が通過しました。Rust は27件成功し、fmt・Clippy・pre-commit も通過しました。

修正前の対比較では読取り3コマンドすべてで CPU と壁時計の p95 が改善しました。修正後の HEAD で一時世代 E2E、6コマンドの対比較、agents_ops 全体を再実行しています。結果確認後に PR #2951 を更新し、生データの記録 PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T113229Z_7d6ab0460f23_registry-review-final"]}}