固定testの11 clip・6構成の評価が完了しました。**向きはA0を維持し、補完はE5を表示確認の候補とする判定案です。** E5は事前登録した全条件に合格しました。結果と実行証拠を担当issueに追記し、投稿内容を照合しました。[#2855の記録](https://github.com/Motoki0705/tennis-lab/issues/2855#issuecomment-7272717324)

| E5の主な判定条件 | validationの差［95%区間］ | testの差［95%区間］ |
|---|---:|---:|
| mesh可用率 | +0.236［+0.115, +0.407］pp | +0.176［+0.024, +0.349］pp |
| 棄却候補との胴体最大残差 | −0.066［−0.124, +0.041］px | +0.064［−0.001, +0.110］px |
| 棄却候補との固定点P95 | −0.045［−0.163, +0.018］px | +0.236［−0.028, +0.473］px |

E5は15区間・53 frameを補完しました。誤ID・退出proxy・区間境界などの禁止条件、補完外の変更は各0件です。現行mesh gate相当を通過したE5補完体はvalidationで5/86、testで1/53でした。testの補完は048・064に46/53 frameが集中し、064 P1 f441では固定点P95が棄却候補より6.26 px増えました。最終採否とknowledge記録PRは、人間の動画確認後に残ります。

E1はtestの非劣性条件に不合格でした。E2・E6はターンのピーク時刻差P95が+0.663［+0.200, +1.188］native frameで、区間上限が+1を超えました。E2の135°以上の差は+3 frame［0, +8］でした。E3に対応する持続型反転候補は両splitで0件です。

比較CLIは照合結果 `matched` で1回実行し、ジョブ `20261130T081540Z_e832bd88a5f9_i2855-frozen-test` が815.145秒で完了しました。保存済み出力の集計は `20261130T084949Z_0a53aa10a96b_i2855-analyze-saved-test-gate-parity` が229.296秒で完了しました。先行集計の失敗は、stage残差の照合を現行と同じfloat32精度に合わせて解消し、採点にはvalidationと同じfloat64を使いました。担当branch `codex/parent-2743-issue-2855-primary` のHEADは `4004ac4acaf086a8511c62695fb6c29200720387` です。

[評価レポート](https://github.com/Motoki0705/tennis-lab/blob/4004ac4acaf086a8511c62695fb6c29200720387/outputs/validation-2855/turn6-test-report.md) · [validation／test比較表](https://github.com/Motoki0705/tennis-lab/blob/4004ac4acaf086a8511c62695fb6c29200720387/outputs/validation-2855/turn6-comparison.csv) · [条件別判定表](https://github.com/Motoki0705/tennis-lab/blob/4004ac4acaf086a8511c62695fb6c29200720387/outputs/validation-2855/turn6-adoption-conditions.csv) · [clip別内訳](https://github.com/Motoki0705/tennis-lab/blob/4004ac4acaf086a8511c62695fb6c29200720387/outputs/validation-2855/turn6-clip-comparison.csv) · [再照合したtest 22配列のSHA-256](https://github.com/Motoki0705/tennis-lab/blob/4004ac4acaf086a8511c62695fb6c29200720387/outputs/validation-2855/turn6-test-reference/heading-array-sha256.json)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}