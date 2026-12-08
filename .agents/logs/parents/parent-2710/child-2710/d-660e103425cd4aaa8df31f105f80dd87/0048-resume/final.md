**A3は32視点の幾何QAに不合格でした。プレー面の89.66%、エプロンの95.14%を編集できましたが、交点欠損が16/88点で上限4点を超えました。** 対応点の変位p95は0.183 pxでした。

A2の欠損27点で最も多く白線と交差したのは影境界で、22点に見られました。交差箇所の両側が実際に編集されていたのは20点です。編集境界は15点で交差し、うち11点では影境界も交差しました。この集計で確認したのは境界と欠損の重なりです。

3方式の比較表と代表4視点の図を記録し、`b9eddd0cf4eb0c64b1c2e95f6780bd1f306cda03` にコミットしました。CPUテスト35件が合格し、knowledge検証はエラー・警告ともに0件です。公開図を保存上限に収まるPNGに変換し、旧図2点は固定コミットへの参照に切り替えました。 [比較表と図](https://github.com/Motoki0705/tennis-lab/blob/b9eddd0cf4eb0c64b1c2e95f6780bd1f306cda03/knowledge/runs/run-court-weather-sun-gsir/README.md)

本番1,024枚は未投入です。pre-push規約テストを登録し、合格後のpushとPR更新が残っています。 [下書きPR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T014152Z_d2521e57adb1_i2710-gsir-floor-apron-prepush"]}}