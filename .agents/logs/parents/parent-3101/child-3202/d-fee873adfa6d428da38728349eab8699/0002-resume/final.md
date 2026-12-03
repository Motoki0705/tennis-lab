[PR #3219](https://github.com/Motoki0705/tennis-lab/pull/3219) のRust検証をローカルjobに引き継ぎました。専用worktreeで `rust-v0.163.0` にパッチを適用し、clear成功・失敗、通知失敗、new・compact時の表示保持に加え、`[local path]` が実際に送るpayloadを検査しました。該当のRustテスト7件は成功しました。

全体テストでは、リリース版の番号と上流のスナップショットが期待する開発版の番号の差で失敗しました。単体テストの版番号を上流の期待値に揃え、通常ビルドは `0.163.0` のまま、全体テストとCLIビルドを再起動しました。

- 旧TUIでは、再開後の入力や通常の `register` でも配送経路は保留のままです。`board inbox --unread` と `board read` で投稿を回収できることを確認しました。自動配送はresumeを通知するパッチ版で会話を開くと再開します。
- 公式配布版 `0.172.0` は隔離app-serverで検証しました。callbackなしで2件の担当が表示され、掲示板通知1件と進行通知2件が同じthreadで別々に受理されました。
- Python回帰テスト15件が成功し、pre-commitのruff・mypyも通過しました。

Rustの結果を受け取ったターンでコミット、push前の規約テスト、同じPRへのpushと本文更新を行います。パッチ版TUIの実機再開は導入時の確認事項です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T234640Z_f91463be9a5d_pr3219-codex-rust-headers","20261202T000012Z_e192d5856339_pr3219-codex-rust-release-tests"]}}