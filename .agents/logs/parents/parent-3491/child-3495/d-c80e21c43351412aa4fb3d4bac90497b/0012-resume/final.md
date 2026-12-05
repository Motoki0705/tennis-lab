**E012 の val 独立再現は未達でした。** 事前登録の4条件のうち3条件を満たしました。無介入の `clip_002` で終了原因が保留になり、M3 は両モードで4/11から3/11に低下しました。公式 `compare` も `adopt: false` でした。 [点別一覧と実行記録](https://github.com/Motoki0705/tennis-lab/blob/d089e03916161aa6180b267b297486d752a52d5d/knowledge/research/match-sequence-confirmation/experiments/E012-val.md)

| 事前登録条件 | 結果 |
|---|---|
| 1. 無介入で正しい確定を保持 | **未達**。M1・M2 は5/11、M3 は4→3/11 |
| 2. 全条件で誤確定を増やさない | 達成。各モードで6→0件 |
| 3. M4 の保持 | 達成。E4 は全6条件で0→5/5。B5 の3 seed平均は0.1%で26.67→66.67%、0.25%で20→60% |
| 4. 正解スコアの包含と経路 | 達成。包含は全条件で11/11、経路がつながる条件は各モードで11/14→14/14 |

main の対照は保存済みの val 採点と全28条件で一致しました。候補は固定 HEAD `d181425fe286e4f97dfaca7537799ee08d66fa56` で1回だけ採点しました。E008 の狭い着地判定で `in` になった val のサーブは0件でした。新規確定・保留・誤確定の点別差は両モード共通の115行で記録しました。

記録のみのコミット `d089e03916161aa6180b267b297486d752a52d5d` を `codex/parent-3491-issue-3495-e002` に push しました。`kg_validate` はエラー・警告ともに0件で、Knowledge CI の起動を確認しました。 [#3495 の実行証拠](https://github.com/Motoki0705/tennis-lab/issues/3495#issuecomment-7430790964) ・ [Knowledge CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47471290993)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}