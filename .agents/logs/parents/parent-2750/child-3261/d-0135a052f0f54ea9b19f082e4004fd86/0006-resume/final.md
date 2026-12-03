正式レビューのmajor 1件に対応し、[PR #3266](https://github.com/Motoki0705/tennis-lab/pull/3266) の本文と差分を更新しました。ブランチは `codex/parent-2750-issue-3261-primary`、HEADは `59aac85b40f328a25f2984976c73cd15fe5d304b` です。

- Rubricは検証済み知識と初回合成に全件・全ゲート合格を要求します。広い本文と拡張合成は、権利などを全件確認し、出典との一致などは群標本で判定します。標本外には層の受入結果を適用し、規則の適用判断を含む章節と高リスク群は全件照合します。
- #3275が使う必須項目 `admission_layer` と `audit_level` をv2の学習行とmanifestに記録します。旧版は `TrainingRowV1` で明示的に読み込みます。並行する #3149 fixer の `curation_baseline.py` を統合する際も、旧版の読み込みに `TrainingRowV1` が必要です。
- 収集監査スクリプトから旧 `LIMITS` を削除し、旧コマンドで26出典・124章節・71,817 tokenを再現しました。

pre-commitと関連pytest 91件が通過しました。push前規約テストは222件が通過し、入口全体で268.34秒でした。新HEADのCIは起動済みで実行中です。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46907550820)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}