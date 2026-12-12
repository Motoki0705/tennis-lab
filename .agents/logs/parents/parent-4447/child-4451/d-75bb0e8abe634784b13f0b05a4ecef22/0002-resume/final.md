独立した CLI 入口が原因で失敗した規約テスト3件に対応し、準備・復元・重みの確認を既存の GRPO CLI に移しました。修正版 `23ee4270e1adf7ea2aa2d06bc84be545b74bb84b` で回帰テスト45件と pre-commit が合格しました。 [#4451 の作業記録](https://github.com/Motoki0705/tennis-lab/issues/4451#issuecomment-7650298222)

push 前検証を独立ジョブで再実行中です。合格時は同じコミットを push し、meiji-ia に2ラウンドの排他試行を投入します。再開時に LSF ID を照合し、試行の結果を監視します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T105453Z_5e7cd3b682bb_grpo-4451-prepush-submit"]},"pr":null,"head":"23ee4270e1adf7ea2aa2d06bc84be545b74bb84b","verification":[{"status":"passed","summary":"修正版で回帰テスト45件とpre-commitに合格"},{"status":"not_run","summary":"独立ジョブでpush前検証を再実行中。合格時にpushしLSF試行を投入する"}]}