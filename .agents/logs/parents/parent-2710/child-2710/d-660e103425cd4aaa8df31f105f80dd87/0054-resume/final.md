**A4は直射影の面積照合で不合格でした。32視点の幾何QAは未実施で、欠損数とプレー面の編集割合は未測定です。**

8光条件すべてで偽側の遮蔽は0%となり、支柱影は4条件すべてで合格しました。実在側の遮蔽面積は6条件で保存値と異なり、最大差は+252床点（+0.161ポイント）でした。この面積差を許容して、凍結済みの32視点QAへ進むか親の判断が必要です。 [計測記録](https://github.com/Motoki0705/tennis-lab/blob/b9bd0b3fd320c2e54f62ff5c3cb47ec6b198ffc6/knowledge/runs/run-court-weather-sun-gsir/floor-filtered-direct-evidence.json)

1,024枚分の生成定義は256視点ずつ4件に分けて照合済みで、投入は0件です。今回のGPUキュー占有は23.22秒、S1累計は2.243時間でした。A4の本番費用は未計測です。A3の参考外挿は0.26〜1.11 GPU時間です。 [GS-IR fork `027a0cf698b391924c4d8ade59d5c4647db1c941`](https://github.com/Motoki0705/GS-IR/commit/027a0cf698b391924c4d8ade59d5c4647db1c941)

`codex/parent-2710-issue-2710-sun` のHEAD `b9bd0b3fd320c2e54f62ff5c3cb47ec6b198ffc6` をpushし、ドラフトPRの実行証拠を更新しました。関連CPUテスト14件とpre-push規約テスト113件が合格し、CIとKnowledge libraryが起動しました。 [PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}