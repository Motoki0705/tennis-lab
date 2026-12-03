CUDA の FP32 オフセットビュー試験が通過しました。本番 TensorRT の観測336行・対応付けの再crop84行は、修正前の PR HEAD と生出力・正規化後の両方でバイト一致しました。固定7本の下流比較は初回の結果を引き継ぎます。

修正後 HEAD `de3067dae925640c5e1dbcff6fc8b997c6658121` で push 前の規約テストを起動しました。結果を確認してから [PR #3346](https://github.com/Motoki0705/tennis-lab/pull/3346) の既存ブランチに push し、修正コミット・試験名・利用先一覧をPR本文に追記します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T035257Z_d37985c1d83a_i3321-review-prepush"]}}