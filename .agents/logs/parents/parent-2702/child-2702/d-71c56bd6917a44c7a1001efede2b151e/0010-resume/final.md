TRT16はSwin-L・ViT-Lとも、workspace 2 GiBでの再試行でもtactic選択時にError Code 10で失敗しました。要求量は2.434 / 2.649 GiBで、1 GiB設定から各モデルで正確に1 GiB増えました。観測NVMLピークは4.822 / 4.947 GiBで、必要なworkspaceと失敗した演算は未特定です。planが生成されず、parity・全件精度・速度は欠測です。

ONNXと4件のreceiptのSHA-256、終了コード、実行HEADを照合し、結果を `3a1e5802f72e90ec12a0d9c5a1160ebe853b8e03` に記録しました。knowledge検査とBash構文検査は成功し、push前の規約テストを実行中です。 [PR #3197](https://github.com/Motoki0705/tennis-lab/pull/3197)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T231031Z_ed0929ffe366_codino-trt-retry-results-prepush"]}}