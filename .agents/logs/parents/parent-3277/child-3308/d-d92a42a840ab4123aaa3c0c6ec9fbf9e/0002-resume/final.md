E003 は validation 11 clip で採否規則を満たしました（`eligible=true`）。82件を再配置し、70フレームを回収しました。残り12件は、残存視点の最大残差が増えたため棄却しました。

| 主指標 | 基準 → E003 | 差の95%区間 |
|---|---:|---:|
| mesh 可用率 | 99.66465% → 99.85706% | +0.09381〜+0.33841 pp |
| 消失区間 | 46 → 32 | −23〜−6件 |
| 幾何参照と135°以上の差 | 22 → 22 | 0件 |
| heading P95 | 17.00394° → 17.00394° | 0° |

全副指標の差は0でした。E002 と共通の70フレームでは、残存視点の胴体最大残差の中央値が **17.73 → 11.03 px** に下がりました。一方、回収行に接する隣接フレーム間で **135°以上の yaw 変化が0 → 3件** に増え、最大は176.72°でした。

実装は `codex/parent-3277-issue-3308-e003` の `8a2ff8bef2893592bc287a03b970b0c8662907c6` です。pytest 60件と pre-commit が通過し、設定無効時は基準と全11 clip の NPZ が SHA-256 まで一致しました。初回の補助診断はシンボリックリンクを含む入力パスで失敗し、実パスでの再試行が完了しました。

全指標、clip 別集計、判定、実行時間、SHA-256 は実験記録に収録しました。[E003 実験記録](https://github.com/Motoki0705/tennis-lab/blob/8a2ff8bef2893592bc287a03b970b0c8662907c6/outputs/e003/validation-qIHTIZyt/E003.md) · [回収70フレームの品質 CSV](https://github.com/Motoki0705/tennis-lab/blob/8a2ff8bef2893592bc287a03b970b0c8662907c6/outputs/e003/validation-qIHTIZyt/recovered-frames.csv)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}