[PR #3212](https://github.com/Motoki0705/tennis-lab/pull/3212) に正式レビューのmajor指摘5件を修正し、`codex/parent-3101-issue-3200-primary` の HEAD `2f05e66d94e22ceea6bfd89f274db6034eabd7cd` をpushしました。

| 指摘 | 修正前に再現した不具合と修正後の確認 |
| --- | --- |
| 担当の認可 | v7・v8とも索引と担当レコードが食い違うと旧セッションの6操作が通っていました。`test_board_rejects_reads_and_writes_after_incomplete_registry_handoff[7/8]` で全操作の拒否を確認しました。 |
| 回答の出典 | 対象違いの質問へのWeb返信が合意と通知に使えていました。`test_v8_web_reply_to_peer_question_requires_matching_optional_subject` で両方の拒否と、対象が一致する場合・対象がない場合の成功を確認しました。 |
| Claudeの復帰 | v8移行後の復帰で保留配送が止まっていました。`test_claude_rechecks_connection_to_resume_v7_held_delivery_in_v8` で、接続を再検証し、元の冪等キーで一度だけ配送することを確認しました。 |
| 名前の引退 | dispatcherの正常終了と、引継ぎ後のGitHub取得失敗で名前が残っていました。両経路での引退と、旧世代が解除した場合にWebが履歴へ移し、次の同期が引退を保存することを確認しました。 [回帰テスト3件の詳細](https://github.com/Motoki0705/tennis-lab/pull/3212#正式レビュー1回目への対応) |
| 解除済み番号での改名 | 解除済みの親番号から現担当の名前を変更できていました。`test_v8_rename_by_parent_rejects_released_assignment` で拒否され、名前と改名履歴が変わらないことを確認しました。 |

回帰テストは **795件成功、1件スキップ**（224.03秒）。push前の規約テストは **120件成功**（pytest起動から58.79秒）で、pre-commitのRuff・mypyも通過しました。一時DBでは旧世代のv7読み書きと配送経路の互換、およびv8移行後の旧世代による拒否を確認しました。実ブラウザの1件はPlaywrightの実行環境がなくスキップしました。本番DBの移行は第4段階です。 [PRの実行証拠](https://github.com/Motoki0705/tennis-lab/pull/3212#実行証拠)

PRはreadyで、[新HEADのCI](https://github.com/Motoki0705/tennis-lab/actions/runs/46757486492) は進行中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}