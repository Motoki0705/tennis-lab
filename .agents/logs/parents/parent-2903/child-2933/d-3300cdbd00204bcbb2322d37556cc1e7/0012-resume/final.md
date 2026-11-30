[PR #2951](https://github.com/Motoki0705/tennis-lab/pull/2951) の修正を `2868f0aa8e1b748cfe07e09c38faa9618c19086a` にコミットしました。

- 未完了の expiry journal がある間は、通常の書込みを `registry_expiry_journal` で拒否します。中断復旧試験では、別の親の書込みを挟んでも journal と永続データが保たれ、期限切れ処理による復旧後に書き込めることを確認しました。
- レビュー照合と worker 参照に実行根拠の検証を適用しました。`test_review_request_refuses_invalid_saved_peer_review` の2ケースでは、修正前に新しい進行が作られ、修正後は `schema_version: 99` と無効な権限を `registry_format` で拒否し、進行を作らないことを確認しました。ロック再取得後に変更された記録も再検証します。
- 関連 pytest 31件と、追加した再検証ケースを含む契約試験の絞り込み7件が通過しました。Rust は27件成功し、fmt・Clippy・pre-commit も通過しました。

最終 HEAD の一時世代 E2E、読取り・書込み各3コマンドの対比較、agents_ops 全体 pytest を、同じローカルジョブで順に実行しています。結果を確認してから実装 PR を push・更新し、計測の生データを別の記録 PR にまとめます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T102814Z_dc9c3b266c32_registry-major-review"]}}