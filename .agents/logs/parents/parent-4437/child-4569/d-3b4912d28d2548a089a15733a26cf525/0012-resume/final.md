マージコミット `6bb0dd338612c979f14afaf99161e764dcde3321` で受入確認を完了しました。

- **同値検査** — 1,300・1,800 clipともに3段階すべて差分0件。前回の集計結果とも完全一致しました。
- **短い学習** — DPTは151.77秒、ConvNeXtは63.57秒で各8更新と評価1回を完走。実験設定と記録の一致を確認しました。前回との損失・評価値には小差があります。
- **Meiji 4cam** — 同期47／11／11 clipの窓を構築し、B1の境界8点すべてで非ゼロのheatmapを確認しました。

[検証結果を#4569に記録しました](https://github.com/Motoki0705/tennis-lab/issues/4569#issuecomment-7665339659)。新たな欠陥や親への判断依頼はありません。コード変更・pushは行っていません。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4630,"head":"b5bfb7855f9bca56044c97460e9e924e8cb57ddc","verification":[{"status":"passed","summary":"マージ版6bb0dd338と旧版00f77c889の1,300・1,800 clip同値検査はfacts・pixels・augmentationすべて差分0件。10,023.706秒で完了"},{"status":"passed","summary":"DPTとConvNeXtが各8更新・評価1回を完走。dataset digest、clip・split、解決済み設定、seed、Git commitとcheckpointの一致を確認"},{"status":"passed","summary":"Meiji 4camの同期47/11/11 clipから窓を構築し、境界8点すべてのheatmap最大値0.997029〜0.999646を確認"}]}