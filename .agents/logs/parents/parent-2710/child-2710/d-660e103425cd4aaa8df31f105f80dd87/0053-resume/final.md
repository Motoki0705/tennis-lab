**A4は直射影の面積照合で不合格でした。32視点の幾何QAは未実施で、欠損数とプレー面の編集割合は未測定です。**

8光条件すべてで偽側の遮蔽は0%となり、支柱影も4条件すべてで合格しました。実在側の遮蔽面積は6条件で保存値と異なり、最大差は方位0°・高度45°の **+252床点（+0.161ポイント）** でした。この差を許容して32視点QAへ進むか、親の判断が必要です。 [計測記録](https://github.com/Motoki0705/tennis-lab/blob/b9bd0b3fd320c2e54f62ff5c3cb47ec6b198ffc6/knowledge/runs/run-court-weather-sun-gsir/floor-filtered-direct-evidence.json)

1,024枚分の生成定義を256視点ずつ4件に分けて照合しました。生成は未投入です。今回のGPUキュー占有は23.22秒、S1累計は2.243時間です。A4本番費用は未計測で、A3の参考外挿は0.26〜1.11 GPU時間です。 [再現手順](https://github.com/Motoki0705/tennis-lab/blob/b9bd0b3fd320c2e54f62ff5c3cb47ec6b198ffc6/knowledge/runs/run-court-weather-sun-gsir/README.md) · [GS-IR fork `027a0cf698b391924c4d8ade59d5c4647db1c941`](https://github.com/Motoki0705/GS-IR/commit/027a0cf698b391924c4d8ade59d5c4647db1c941)

CPUテストは14件合格（追加6件、4.59秒）。ローカルHEAD `b9bd0b3fd320c2e54f62ff5c3cb47ec6b198ffc6` のpre-push規約テストを起動しました。成功後にpushし、既存のドラフトPRへ結果を反映します。 [PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T021951Z_51e29a161846_i2710-gsir-floor-filtered-prepush"]}}