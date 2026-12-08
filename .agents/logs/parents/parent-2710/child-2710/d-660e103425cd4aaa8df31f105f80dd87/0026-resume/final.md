30,000更新のS1は、直射のv2基準で8条件すべて不合格でした。偽の遮蔽は床ROIの14.27〜18.88%で、浮遊成分は最大0.235%でした。主因は床の自己遮蔽です。支柱影の終端差は測定した4条件で0.061〜0.118 mとなり、許容差0.188 m以内でした。 [8条件の内訳・撮影寄与・実行証拠](https://github.com/Motoki0705/tennis-lab/blob/712fb1159395a68ab91c2f8e86ad79e328eb2c45/knowledge/runs/run-court-weather-sun-gsir/shadow-v2-baseline-evidence.json)

深度biasの0・1・2・4・8 texel相当を比較するjobを投入しました。CPUテストは本体32件、fork側3件が通過しました。S1の累計は1.491 GPU時間です。 [GS-IR fork `51d78266a16ed90dd019b7c3a31b036465ea6618`](https://github.com/Motoki0705/GS-IR/tree/51d78266a16ed90dd019b7c3a31b036465ea6618)

[#3193](https://github.com/Motoki0705/tennis-lab/pull/3193) 向けのローカルHEADは `712fb1159395a68ab91c2f8e86ad79e328eb2c45` です。pushは比較結果の記録後です。合格時の工程順には確認点があります。GS-IRの材質分解はAO bakeの出力を必須入力として読むため、実行順はAO bake → 材質分解になります。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203603776019819483_2026-12-04T14-57-03-980180516Z_4161000_i2710-gsir-shadow-v2-bias.job"]}}