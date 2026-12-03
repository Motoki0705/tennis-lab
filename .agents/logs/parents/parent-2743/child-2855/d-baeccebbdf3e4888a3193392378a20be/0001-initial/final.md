validation 11 clipで既定の5構成を比較し、D0の代表6 clipでA1・A2・C2を各6設定比較しました。比較CLI本体との照合は8 clip×5構成まで一致しています。今回のclip読込はvalidationに限定しました。 [#2855の計測記録](https://github.com/Motoki0705/tennis-lab/issues/2855#issuecomment-7252971868)

| 構成 | 幾何参照との差 中央値[local path] | 固定点の再投影P95 | ターンのピーク時刻差P95 | 振幅比P10 | mesh可用率 |
|---|---:|---:|---:|---:|---:|
| E0 現行 | 4.62°[local path] | 11.75 px | 200.2 ms | 0.587 | 98.068% |
| E1 One Euro | 5.47°[local path] | 12.07 px | 183.5 ms | 0.550 | 98.068% |
| E2 時間窓 | 4.64°[local path] | 11.75 px | 183.5 ms | 0.583 | 98.068% |
| E4 線形＋SLERP | 4.62°[local path] | 11.75 px | 200.2 ms | 0.587 | 98.304% |
| E5 GP＋SLERP | 4.62°[local path] | 11.75 px | 200.2 ms | 0.587 | 98.304% |

headingは強い共通参照29,179 frame、再投影は共通2,363,863点、ターンは61件です。heading P95のclip平均のE0差は、ペア付きbootstrap 95%区間でE1が **+2.486°［+1.842, +3.139］**、E2が **+0.008°［−0.064, +0.072］**。緩動作の角jerk P95はE0の2,184 rad/s³からE1で250、E2で222に低下しました。E2は90°の人工スパイクをP95 3.7°まで抑えましたが、自然データのheading改善は確認できていません。 [全指標・bootstrap・12件の内訳](https://github.com/Motoki0705/tennis-lab/blob/d648f56c911a523e465aa224d767ef00ebb12e95/outputs/validation-2855/comparison-summary-grid.json)

**採否案はA0維持、B1保留、C1/C2は回復区間の再投影を確認するまで保留**です。E4/E5は各24区間・86 frameを回復し、可用率の増分は+0.236ポイント［+0.115, +0.407］でした。連続消失は47→23区間、最長は両方式とも5.339秒。誤ID・退出proxy・区間越境の検査は各0件でしたが、回復区間の再投影P95は6 clipで40 pxを超えました。既定E5は12 frameの人工欠落でroot誤差P95を35.96→14.69 mmに縮め、自然データではE4と同じframeを回復しました。幾何参照と再投影は身体配置と観測を共有し、人工破損は元推定への復元一致度を測っています。実退出の判定には既存の追跡と幾何proxyを使いました。 [評価計画と結果](https://github.com/Motoki0705/tennis-lab/blob/d648f56c911a523e465aa224d767ef00ebb12e95/outputs/validation-2855/planning.md)

- **比較設定と閾値の案**はA1が2 Hz・beta 0.7、A2が0.15秒・1×10⁻⁶ s⁴、C2が片側3 frame・kernel 0.08秒です。heading P95増分1°、固定点再投影P95増分1 px、ターンのピーク時刻差P95増分1 native frame、振幅比P10低下0.10、禁止条件0件を提案します。追加未来参照の上限案はA1が0、A2が67 ms、C1が201 ms、C2が251 msです。 [validation記録JSONの下書き](https://github.com/Motoki0705/tennis-lab/blob/d648f56c911a523e465aa224d767ef00ebb12e95/outputs/validation-2855/validation-record-draft.json)
- **E3と2×2**について、D0の急変12件で強い参照が両端にあったのは023 P4の1件でした。推定は140.49°、参照は37.20°動き、参照との差は125.0°→21.7°でした。急変前の一致から持続する逆向きへ移る条件を満たした例は0件です。E6は選定したA/BとCを同じ設定で組み合わせ、片軸が現行維持なら既存の単独条件を参照します。#2871のmerge後は `heading_reference()` の1か所で正式な角度とmaskへ差し替え、同じvalidationを再採点してから親が設定を確定します。 [#2871](https://github.com/Motoki0705/tennis-lab/issues/2871)
- **比較動画**は同期4視点と同一視点のraw/refined 3Dを60000/1001 fpsで並べ、ID・元frame・補完状態を表示する案です。033の8 frame補完、023のターンと改善・悪化例、012の急変、022の再観測、024のBlender頂点補間を確認します。既存rendererとD0のPC2を使います。CPU pilotは2.69秒[local path]、7窓の見積もりは約30〜40分です。 [動画計画](https://github.com/Motoki0705/tennis-lab/blob/d648f56c911a523e465aa224d767ef00ebb12e95/outputs/validation-2855/planning.md) [計時結果](https://github.com/Motoki0705/tennis-lab/blob/d648f56c911a523e465aa224d767ef00ebb12e95/outputs/validation-2855/video-pilot.json)

実行HEADは `d648f56c911a523e465aa224d767ef00ebb12e95`、D0 manifest SHA-256は `6cd26882b242cdce2a3473e3261e6b52736b0e0083f530c6a9a7aa42cb4a2609` です。設定比較ジョブ `20261129T075719Z_d33079c6555e_i2855-val-grid-v2` は501.510秒、動画pilot `20261129T080421Z_91f0445a68a9_i2855-val-video-timing` は38.405秒で成功しました。設定比較の初回はモデル資産の相対パスで失敗し、絶対パスに修正して再実行しました。比較CLIの終了後に全11 clipの読戻しを照合し、人工破損のCOCO17・回転・境界指標を集計します。 [入力と成果物のSHA-256](https://github.com/Motoki0705/tennis-lab/blob/d648f56c911a523e465aa224d767ef00ebb12e95/outputs/validation-2855/input-sha256.json)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T074921Z_508f46443679_i2855-val-baseline"]}}