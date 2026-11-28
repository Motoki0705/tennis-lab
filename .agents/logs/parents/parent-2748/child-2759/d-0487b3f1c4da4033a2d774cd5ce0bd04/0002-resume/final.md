正式レビューのmajor 3件を修正し、同じブランチへpushしました。ReadyのPR本文に、新しいHEADと検証証拠を反映しました。 [PR #2769](https://github.com/Motoki0705/tennis-lab/pull/2769)

ブランチ `codex/parent-2748-issue-2759-primary`  
HEAD `92a22172ebad7bd2c2475ac367f4dc3f24fa6236`

1. 球が1フレームだけ有効、または接触前後の速度が揃わず、到達圏内に両手首欠測の同側選手がいる場合は保留します。
2. ネット際では順位を問わず、到達可能な反対側・側不明の候補を確認します。反対側の選手が3位になるダブルス例で保留を検証しました。
3. DB保存前に対象動画の全クリップ、採用shotの属性、出典ハッシュを照合します。欠落クリップ、status不一致、clip側・shot側のハッシュ不一致で推定行が残らないことを実DBで確認しました。

既存GTと監査目録のSHA-256は固定時と一致しました。valで同じ閾値が選ばれ、`court-hitter-v2.217835f4f9d0` をコミットで固定した後にtestを再評価しました。

| Split | 正しく確定 | Coverage | 確定時正解率 | 誤確定 |
|---|---:|---:|---:|---:|
| val | 59/60 | 98.33% | 100% | 0/60 |
| test | 49/51 | 96.08% | 100% | 0/51 |

保留3件はいずれも `too_far` で、接触窓内に実際の打者の有効観測がありませんでした。 [評価レポート](https://github.com/Motoki0705/tennis-lab/blob/92a22172ebad7bd2c2475ac367f4dc3f24fa6236/knowledge/runs/run-i2759-v4-hitter-rule-eval/README.md)

単体87件、PostgreSQL 17.12結合13件、`kg_validate.py`、pre-commitのRuff・mypyが通過しました。#2767の固定版で取り込んだ実データ全69クリップ330件を保存・照会し、全件の出典ハッシュ一致と再実行時の更新0件を確認しました。専用Composeは停止済みです。PR CIの確認は親のレビュー進行に引き渡します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}