GPUジョブは、標準・多視点の1／4ワーカーと固定mainの `clip_027` 生成の全5実行が終了値0でした。検証HEADは `334a5ae2947da69a44800f5bf840329a575d982e`、合計実行時間は49.2分でした。

成果物のバイト照合と、固定mainの完成マーカー・コンポーネントキャッシュの再利用確認をCPUジョブに登録しました。両方の結果を照合してから、PR #3385 の更新可否を判断します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T081954Z_d91f8864a2b6_i3300-review-artifact-parity","20261203T081954Z_71da6a9ee849_i3300-review-main-cache-reuse"]}}