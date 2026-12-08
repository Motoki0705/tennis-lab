S1の直射v2は **2 texel相当**で合格しました。8条件の偽の遮蔽は0.15〜3.71%、支柱影の終端差は最大0.089 mでした。GPU累計は1.506時間です。 [候補別の結果と実行証拠](https://github.com/Motoki0705/tennis-lab/blob/3ead3839ab006cf91b9f7389dc03d8a82badfbb2/knowledge/runs/run-court-weather-sun-gsir/shadow-v2-bias-evidence.json)

[#3193](https://github.com/Motoki0705/tennis-lab/pull/3193) に `3ead3839ab006cf91b9f7389dc03d8a82badfbb2` をpushし、PR本文を更新しました。規約テスト113件は合格し、GitHubのCIとKnowledge libraryが起動しました。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47368312444) · [Knowledge library](https://github.com/Motoki0705/tennis-lab/actions/runs/47368312301)

本番ジョブの投入順について親の判断が必要です。指示は材質分解→bakeですが、GS-IRの材質分解は完成済みAO volumeを必須入力にしています。**AO bake→材質分解→32視点QA→合格時のみ1,024枚生成**の順で投入してよいか確認をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}