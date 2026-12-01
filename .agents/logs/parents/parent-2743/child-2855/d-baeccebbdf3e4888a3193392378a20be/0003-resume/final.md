validation 11 clipの追加分析を完了しました。**E2は急変のピークを抑えましたが、大きな方向誤差が減った証拠は弱く、A0維持を支持します。補完も、回復86 frameを一括採用する根拠としては弱い結果でした。**

### 向き

強い共通参照29,179 frameでの集計です。各セルは **frame数・区間数・合計秒数** です。

| 円周差 | E0 | E1 | E2 |
|---|---:|---:|---:|
| 90°以上 | 35・14・0.584 | 36・13・0.601 | 33・13・0.551 |
| 135°以上 | 25・11・0.417 | 27・11・0.450 | 24・12・0.400 |

135°以上のframe数のE0差は、clip単位のペア付きbootstrapでE1が **+2［95%区間 0, +5］**、E2が **−1［−6, +3］**。E2の区間数は **+1［0, +3］** でした。選定設定のheading P95増分はE1が+1.300°、E2が−0.014°でした。

D0の急変12件でE2の最大1 frame差は10件で低下し、ペア差中央値は **−34.38°［−36.74, −0.09］**。4件では前後の向きがE0と10°以内で一致し、変化がより多くのframeに分散しました。片端の強い参照がある5件ではE2が4件で改善し、023 P4 f1287では誤差が **9.96°→44.23°** に増えました。 [12件の急変窓・片端5件・全bootstrap区間](https://github.com/Motoki0705/tennis-lab/blob/d648f56c911a523e465aa224d767ef00ebb12e95/outputs/validation-2855/turn2-report.md)

### 補完

#2823のCPU replayから、回復86 frame中 **81 frame・21区間** で同一frameの棄却候補を取得できました。E4・E5の結果はこの81 frameで一致しました。

| 同一frameの観測点 | 棄却候補の中央値 | E4・E5の中央値 | ペア差中央値［区間bootstrap 95%］ |
|---|---:|---:|---:|
| 胴体最大残差 | 43.322 px | 43.127 px | −0.066［−0.124, +0.041］px |
| 固定点P95 | 40.978 px | 40.994 px | −0.045［−0.163, +0.018］px |

胴体最大残差の中央値は、直前・直後の採用体で **32.61・32.27 px**、回復体全体で **42.91 px**。現行gate相当を通過した回復体は両方式とも **5/86（5.8%）** でした。棄却候補があった81 frameでは1件で、40.1198→39.9986 pxの境界例です。残る5 frameは関節支持不足でfit自体がなく、近い区間端の身体を固定すると5/5、補完では4/5が通過しました。40 pxは現行gateの通過率の算出に使いました。 [区間ごとの前後比較](https://github.com/Motoki0705/tennis-lab/blob/d648f56c911a523e465aa224d767ef00ebb12e95/outputs/validation-2855/turn2/gap-episodes.csv)

部位別では左足首・左肘・左手首の残差が両方の身体で大きく、左足首のP95は63.68→62.97 pxでした。033 P5 f366の右手首は同じframeでcam2の残差が増え、cam3では減りました。この観測から打球姿勢の正しさまでは判定できません。 [部位別・frame別の全結果](https://github.com/Motoki0705/tennis-lab/blob/d648f56c911a523e465aa224d767ef00ebb12e95/outputs/validation-2855/turn2/summary.json)

実行HEADは `d648f56c911a523e465aa224d767ef00ebb12e95`。ジョブ `20261129T083634Z_7ef424acdbe6_i2855-val-turn2` は **128.581秒、終了値0** でした。clip 033の初回smokeはアーカイブの相対パスで停止し、絶対パスへ解決して再検証しました。入力はD0のvalidationに限定し、manifest・trace・コードのSHA-256を結果に収録しています。 [実行記録](https://github.com/Motoki0705/tennis-lab/blob/d648f56c911a523e465aa224d767ef00ebb12e95/outputs/validation-2855/turn2/job-receipt.json) [解析コード](https://github.com/Motoki0705/tennis-lab/blob/d648f56c911a523e465aa224d767ef00ebb12e95/outputs/validation-2855/turn2_validation.py) [#2855の証拠](
https://github.com/Motoki0705/tennis-lab/issues/2855#issuecomment-7253294985)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}