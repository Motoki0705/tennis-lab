正式レビューの major 4件を同じブランチに反映し、PR 本文の受入証拠と実行証拠を更新しました。`Closes #3204` と実機確認の記述を保持しています。 [PR #3285](https://github.com/Motoki0705/tennis-lab/pull/3285)

ブランチ `codex/parent-3101-issue-3204-primary`  
HEAD `8d60e4da8ff74c43d8e84cc1982aa7c026b03a90`

| 指摘 | 修正と回帰確認 |
|---|---|
| 分割保存の中断 | ジャーナルと索引を照合して復旧するようにしました。`test_interrupted_split_owner_save_preserves_peer_and_can_be_retried` は修正前に解除・登録・引継ぎ開始・受領の4ケースで `registry_mismatch` を再現しました。修正後は再試行が成功し、別の親の担当と証拠を保持しました。 |
| `parent status` の通知 | 3種の通知で同じ呼出し元の識別を使います。`test_parent_status_reports_inherited_main_ci_for_the_verified_engine` は修正前にClaude・Codexで通知の欠落を再現しました。修正後はagyを含む3エンジンで対象親だけに表示しました。 |
| Codex キューの未受領通知 | キュー受理済みの通知を元の配送キーのまま引き継ぎます。`test_handoff_preserves_unreceived_main_ci_after_codex_enqueues` は修正前に通知の欠落と受領の拒否を再現しました。修正後は前任・後任の受領と二重配送の防止を確認しました。 |
| レビュー部分再開 | 配送前に確認済み位置を照合します。`test_handoff_inherits_pending_review_and_worker_receipts` は修正前に再開対象のPRにも呼び鈴が送られることを再現しました。修正後は未選択のPRにだけ配送しました。 |

関連テスト208件、最終差分の回帰12件、移行・有効化7件、push 前の規約テスト155件が成功しました。pre-commit と Clippy も成功しました。Rust は4件成功し、計測用1件は既定の `ignore` です。

実機確認はマージと本番有効化の後に親が行います。 [PR CI 起動済み](https://github.com/Motoki0705/tennis-lab/actions/runs/46918230863)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}