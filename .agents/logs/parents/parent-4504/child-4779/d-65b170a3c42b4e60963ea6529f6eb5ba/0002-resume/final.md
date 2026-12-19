[PR #4794](https://github.com/Motoki0705/tennis-lab/pull/4794) を ready で作成しました。競合はありません。

- reviewed 最善推定の保留は **1,001 → 609 セル**。見込みと一致しました。
- 勝者・得点、人の採用済みラベル、サーブの unknown は維持しました。
- annotated の勝者側への誤った失点は **21 → 0 件**です。
- Ruff・mypy と規約テスト 289 件が合格しました。専用 DB 3 件は削除済みです。

**親への判断依頼**　analytics のテストは 1,115 件合格、1 件失敗です。変更前でも同じ OmegaConf 警告による CLI 出力検査の失敗を再現しました。共通設定の修正を別途扱うか、既存の失敗として受理するかの判断をお願いします。

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":4794,"head":"565ef6e4ed0339b94f4c9ddba5bb62464639f8f3","verification":[{"status":"passed","summary":"match_001 の reviewed 最善推定は保留1001→609。strict は2744を維持し、推定0件。人の確認結果を維持。"},{"status":"passed","summary":"annotated 最善推定は選手別失点原因28セルのみ変更。勝者側への誤帰属21→0件。"},{"status":"passed","summary":"対象118件、Ruff・mypy、pre-commit、独立ジョブのprepush 289件に合格。専用DB3件の残存0。"},{"status":"failed","summary":"analytics 全体1115件合格、1件失敗。共通設定のOmegaConf警告によるCLI標準エラー検査の失敗を変更前でも再現。当該警告のみ除いた診断は合格。共通設定の対応方針を親に依頼。"},{"status":"not_run","summary":"GitHub Actionsは未実行。"}]}