#3144 の ready PR を作成しました。[PR #3267](https://github.com/Motoki0705/tennis-lab/pull/3267)

- Branch `codex/parent-2750-issue-3144-primary`、HEAD `05841029a58dc95a0fe9ac57f0b7bf25edb546e2`
- `data/event_vlm/event-vlm-sft-v1` に A1 3,349件、A2 22件、val 848件、test 664件を固定しました。版内3,521ファイルと明治の参照窓4,392本のSHA-256が一致し、split間の衝突とval/testの教師は0件でした。可変PTSの15窓も再生成で一致しました。[再現記録](https://github.com/Motoki0705/tennis-lab/blob/05841029a58dc95a0fe9ac57f0b7bf25edb546e2/knowledge/nodes/event_vlm/000005-run-i3144-event-vlm-sft-v1.md)
- 固定4モデルでassistant-only loss、上限超過の拒否、packing境界を検証しました。実測100条件で最大4,543 token、8,192超過は0件でした。[実測表](https://github.com/Motoki0705/tennis-lab/blob/05841029a58dc95a0fe9ac57f0b7bf25edb546e2/knowledge/runs/run-i3144-event-vlm-sft-v1/token-summary.md)
- 各少数クラスの支持数をtrain 30・val 20・test 20接触と仮置きすると、不足はそれぞれ90・87・89接触です。[データカード](https://github.com/Motoki0705/tennis-lab/blob/05841029a58dc95a0fe9ac57f0b7bf25edb546e2/knowledge/runs/run-i3144-event-vlm-sft-v1/DATA_CARD.md)

pre-commit、関連回帰822件、固定processorテスト12件、CLIテスト6件が通過しました。最終HEADのpush前規約テストは293件成功し、372.28秒でした。映像の重複検査は保存来歴とSHA-256での照合です。GitHubのCIとKnowledge libraryは実行中です。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46897048990) · [Knowledge library](https://github.com/Motoki0705/tennis-lab/actions/runs/46897048774)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}