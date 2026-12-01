#3112 の実装を `codex/parent-2742-issue-3112-primary` の `3d8bf0b6a57875e09da4aefc4abfe7ace7649e87` にコミットしました。

標準pipelineと `TemporalPlacementConfig()` の既定をS1の800にそろえました。保存バッチ・v5 replay・Blender成果物では記録値200を読み込み、上限の記録が欠けている場合はエラーになります。

関連テスト178件が33.53秒で通過し、pre-commitのRuff・mypyも通過しました。push前の規約テストはローカルジョブで実行中です。結果を受け取った後にpushし、main向けのready PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T140111Z_86926ef40697_issue-3112-prepush"]}}