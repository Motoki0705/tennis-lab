正式レビューのmajor 5件を修正し、#3504を閉じるready PRを作成しました。 [PR #3507](https://github.com/Motoki0705/tennis-lab/pull/3507)

- ブランチ `codex/parent-3481-issue-3504-primary`、HEAD `122f7619200efa156d761249cd4409ecabe2407b`
- 影響範囲のpytest 262件、回帰・文書検証157件（一部重複）、pre-commit、push前の規約テスト304件が通過しました。
- 実リポジトリのdry-runでは、12月4日〜7日（JST）の集約Issue作成予定1件、終了対象0件を確認しました。集約本文の上限はUTF-8で48,000バイトです。

通常CIは起動済みです。PRラベラーでは #3503 と同じ `startup_failure` が記録され、ジョブは起動しませんでした。 [通常CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47317299724) · [PRラベラー](https://github.com/Motoki0705/tennis-lab/actions/runs/47317299737)

旧PR #3503 のクローズ、ラベル同期、タイマー導入、実運用1周期の確認（ac-6）は親の担当です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}