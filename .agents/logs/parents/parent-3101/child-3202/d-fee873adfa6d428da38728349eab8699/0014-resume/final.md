正式レビューのmajor 7件を、既存のready PR #3219へpushしました。ブランチは `codex/parent-3101-issue-3202-primary`、HEADは `cef855814a83601f10b413c8b31fa8c3a1beab16` です。受入条件と実行証拠をPR本文で更新し、新HEADのCI起動を確認しました。 [PR #3219](https://github.com/Motoki0705/tennis-lab/pull/3219) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46888643174)

| 指摘 | 修正前に確認した失敗 | 修正と回帰テスト |
| --- | --- | --- |
| 1 main CIの通知先 | 引継ぎ待ち・解除済み・候補が曖昧な場合に別の親へ通知し、dispatcher受理前は保留理由が欠けた | 候補PRと親の照合を先に行い、配送資格が確定するまで理由付きで保留する。`test_main_ci_waits_for_the_matched_parent` |
| 3 親番号省略時の受領 | 省略すると2件の親がともに受領済みになった | 複数該当時は書き込み前に親番号の指定を求める。1件なら省略できる。`test_main_ci_targets_same_session_parents_independently[agy]` |
| 4 Herdr未登録時のclear | 表示先未登録・表示書き込み失敗・旧payloadの3件で旧threadに通知が届いた | 表示同期に先立って旧経路を保留する。旧payloadで対象を確定できない場合は、別paneの確認済み経路を保ち、未確認経路の再照合を待つ。`test_clear_pauses_codex_receiver_without_herdr_pane_record` |
| 5 resume中の打ち切り | 送信を待つcallbackが試験の締切を超え、強制終了時に送信中の接続が切れた | 別のプロセスセッションで配送を実行し、両ケースで保留3件が届いた。`test_resume_dispatch_outlives_the_tui_callback` |
| 6 移動済みセッションの期限処理 | 保存cwdだけで移動済みの単一・複数担当が解除された | 現在の参照を根拠に停止・解除する。保存PIDは参照確認の対象に残す。`test_expiry_preserves_assignments_with_only_stale_worktree_provenance`、`test_managed_records_make_opaque_pids_related[owner]` |
| 7 再担当後の解除報告 | 中断後に再担当された親が報告から欠けた | 解除と削除intentを同じトランザクションに保存し、後任の担当を保ったまま全件報告する。`test_expiry_reports_every_release_after_reassignment` |
| 8 要約の公開可否 | 4つの書き込み入口で私的なパスを受理し、旧記録からも `status` にパスが出た | 保存前と旧記録の出力時に公開可否を検査する。`test_cli_rejects_private_summary_before_writing`、`test_parent_status_omits_private_legacy_summary` |

**検証**　CI相当のCPU全体は27,950件成功・109件スキップ、PostgreSQLは43件成功しました。CPU初回の2件は期限処理の参照検査と排他テストのfixtureを修正し、PostgreSQLはDockerの起動確認を修正して再実行しました。pre-commitのruff・mypyは通過し、push前の規約テストは120件成功しました（122.64秒）。更新したTUIパッチはCLIビルドに成功し、Rustテストは5,789件成功・8件スキップでした。

指摘2の引継ぎ前通知は #3204 で扱います。パッチ版TUIの実機確認は導入時の確認事項としてPRに記載しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}