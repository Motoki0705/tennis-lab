**SはS1（上限800）を採用候補にし、向きの時間項はB0を維持します。** S1はclip_016のrootを1,006行、meshを986行回復しました。固定test外65本で新規欠測と新規12 m/s棄却は0件でした。R1×S1はvalidationの従来基準を通過しましたが、65本でmeshの新規欠測が690行、非収束が1区間あり、採点前に追記した必須条件を外れました。R2×S1も同条件を外れました。

記録PR [#3001](https://github.com/Motoki0705/tennis-lab/pull/3001) をmain向けのreadyで作成しました。ブランチは `codex/parent-2742-issue-2859-primary`、HEADは `fcfe6b55d562b1e6f24fec074a18f10d327c76b8` です。[Knowledge CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46412970076)

### ④ 固定validationの参照heading

鼻・両耳の主条件は共通14,557行で、90°超の不一致は全条件21件。D0は共通14,592行で全条件32件でした。S0とS1のB0基準値は同じです。[全指標と判定](https://github.com/Motoki0705/tennis-lab/blob/fcfe6b55d562b1e6f24fec074a18f10d327c76b8/knowledge/runs/run-meiji-body-placement-sbr-comparison/README.md#固定validationの参照heading採点と採否)

| 条件 | 主条件の採点可能行 | 中央値 / p95（°） | B0比のp95差（°） | D0 p95（°） |
| --- | ---: | ---: | ---: | ---: |
| B0×S0 | 16,307 | 4.410 / 16.974 | 0.000 | 17.076 |
| B1×S0 | 15,940 | 4.334 / 16.655 | −0.319 | 16.761 |
| B2×S0 | 16,307 | 4.417 / 16.974 | −0.0001 | 17.092 |
| R1×S0 | 16,305 | 4.421 / 16.880 | −0.094 | 16.995 |
| R2×S0 | 14,926 | 4.494 / 17.203 | +0.229 | 17.328 |
| S1（phase 1） | 16,307 | 4.410 / 16.974 | 0.000 | 17.076 |
| S2（phase 1） | 16,307 | 4.411 / 16.950 | −0.024 | 17.066 |
| S3（phase 1） | 16,307 | 4.410 / 16.974 | 0.000 | 17.076 |
| B0×S1 | 16,307 | 4.410 / 16.974 | 0.000 | 17.076 |
| R1×S1 | 16,307 | 4.421 / 16.880 | −0.094 | 16.995 |
| R2×S1 | 16,307 | 4.494 / 17.203 | +0.229 | 17.328 |

### 固定test 4本×8条件

採否をコミット `00b6e5df244677226c485a9756a5cc72dab638b1` に固定してから各条件を1回replayしました。初回の集計エラーは保存済みの32条件から復旧しました。全条件で支持なし急変と新規12 m/s棄却は0件でした。[testの詳細表](https://github.com/Motoki0705/tennis-lab/blob/fcfe6b55d562b1e6f24fec074a18f10d327c76b8/knowledge/runs/run-meiji-body-placement-sbr-comparison/README.md#固定testの結果)

| 条件 | ① 全員mesh有効 / 3,341時刻 | ② 再投影p95差（px） | ④ 参照heading p95（°） | 許容幅を外れた項目 |
| --- | ---: | ---: | ---: | --- |
| B0×S0 | 3,061 | 0.000 | 19.917 | なし |
| B1×S0 | 3,071 | +1.399 | 19.219 | ③ |
| B2×S0 | 3,059 | +1.080 | 19.937 | なし |
| R1×S0 | 2,217 | +1.209 | 19.648 | ①・③ |
| R2×S0 | 2,217 | +2.586 | 20.144 | ①・②・③ |
| B0×S1 | 3,061 | 0.000 | 19.917 | なし |
| R1×S1 | 3,062 | +1.209 | 19.648 | ③ 手首速度誤差 +1.062 m/s |
| R2×S1 | 3,054 | +2.586 | 20.144 | ①・②・③ |

回復の4視点動画は、clip_016 ID 3の[全root回復区間 f0–1005](https://github.com/Motoki0705/tennis-lab/blob/fcfe6b55d562b1e6f24fec074a18f10d327c76b8/outputs/body-placement-sbr-comparison/recovery-review/recovery_clip_016_root_f0-1005.mp4)と、その中の[最長mesh回復区間 f161–1005](https://github.com/Motoki0705/tennis-lab/blob/fcfe6b55d562b1e6f24fec074a18f10d327c76b8/outputs/body-placement-sbr-comparison/recovery-review/recovery_clip_016_mesh_f161-1005.mp4)です。隣接SO(3)角の最大は23.66°、root速度の最大は5.95 m/sでした。既定の切替は動画確認後の別PRです。[F/O/I/Kの判断材料](https://github.com/Motoki0705/tennis-lab/blob/fcfe6b55d562b1e6f24fec074a18f10d327c76b8/knowledge/runs/run-meiji-body-placement-sbr-comparison/README.md#後続比較の判断材料)

同HEADで既存pytest 48件、ruff・mypy、pre-commit、knowledge検査、比較動画15本と実行証拠の照合が通りました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}