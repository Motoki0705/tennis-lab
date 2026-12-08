S1の輝度比方式を実装し、保存済み32視点のCPU採点を開始しました。線形輝度比をA0の床面に適用し、編集対象外の画素は理由別に記録します。合成・マスク・QA合格receiptの照合を含む関連テストは10件合格しました。

固定済み1,024視点の生成ジョブ定義は256視点ずつ4件を準備済みです。生成は採用判断後のため、GPUキューへの投入は0件です。

実装HEADは `b6c3e5f9fa34e80ed58dae7ba053464680b5e6af` です。採点結果の受領後に欠損と編集範囲を確認し、既存の [draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) に反映します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T180226Z_ac15dd5c2689_i2710-gsir-floor-ratio-qa"]}}