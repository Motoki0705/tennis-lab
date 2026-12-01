#3112 の実装をpushし、main向けのready PRを作成しました。 [PR #3124](https://github.com/Motoki0705/tennis-lab/pull/3124)

標準pipelineと `TemporalPlacementConfig()` の既定をS1の800にそろえました。保存バッチ・v5 replay・Blender成果物は記録値200を使い、上限が欠けている場合はエラーになります。

関連テスト178件が33.53秒、push前の規約テスト210件が284.80秒で通過しました。pre-commitのRuff・mypyも通過しました。

ブランチは `codex/parent-2742-issue-3112-primary`、HEADは `3d8bf0b6a57875e09da4aefc4abfe7ace7649e87` です。このHEADのCIは実行中です。 [CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/46664828274)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"ci","pr":3124,"head":"3d8bf0b6a57875e09da4aefc4abfe7ace7649e87","resume_on_success":true,"next_step":"PR CIの結果を対象HEADと照合し、#3112の検証結果を親へ報告する"}}