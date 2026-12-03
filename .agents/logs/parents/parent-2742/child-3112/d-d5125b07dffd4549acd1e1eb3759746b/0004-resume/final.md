#3112 のmain向けready PRで、PRのHEADと成功したPython CIのHEADが一致することを確認しました。結果はPR本文に追記しました。 [PR #3124](https://github.com/Motoki0705/tennis-lab/pull/3124) · [Python CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46664828274/job/142717759218)

標準pipelineとコードの既定はS1の800です。YAMLの差分は身体配置の `max_nfev` のみで、保存バッチ・v5 replay・Blender成果物では記録値200を読み込むことを確認しました。

関連テスト178件、push前の規約テスト210件、pre-commitのRuff・mypyが通過しました。ブランチは `codex/parent-2742-issue-3112-primary`、HEADは `3d8bf0b6a57875e09da4aefc4abfe7ace7649e87` です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}