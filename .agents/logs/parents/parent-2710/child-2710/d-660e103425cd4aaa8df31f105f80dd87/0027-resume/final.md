S1の直射v2は **2 texel相当**で合格しました。8条件の偽の遮蔽は0.15〜3.71%で、支柱影の終端差は最大0.089 mでした。1 texelでは4条件が5%を超え、8 texelでは支柱影の終端が2条件で欠測しました。S1の累計は1.506 GPU時間です。 [候補別の結果とREADME](https://github.com/Motoki0705/tennis-lab/blob/3ead3839ab006cf91b9f7389dc03d8a82badfbb2/knowledge/runs/run-court-weather-sun-gsir/README.md)

[#3193](https://github.com/Motoki0705/tennis-lab/pull/3193) 向けのローカルHEADは `3ead3839ab006cf91b9f7389dc03d8a82badfbb2` です。実行したGS-IR forkは `51d78266a16ed90dd019b7c3a31b036465ea6618` です。規約テストの成功確認後にpushし、PR本文へ追記します。 [GS-IR fork](https://github.com/Motoki0705/GS-IR/tree/51d78266a16ed90dd019b7c3a31b036465ea6618)

本番の投入順は親の判断が必要です。指示は材質分解→bakeですが、既存実装の材質分解は完成済みAO volumeを必須入力にしています。完成geometryとbake設定の一致、凍結した校正32視点と編集対象1,024 IDはCPUで照合済みです。実装の依存順である **AO bake→材質分解→32視点QA→合格時のみ1,024枚生成** で投入してよいか確認をお願いします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T154410Z_3bb2c1d7780a_i2710-gsir-direct-light-v2-prepush"]}}