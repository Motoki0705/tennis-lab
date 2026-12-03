TRT16再試行の記録を `3a1e5802f72e90ec12a0d9c5a1160ebe853b8e03` としてpushしました。規約テスト121件が成功し、PR本文の実行証拠とCI起動を確認しました。 [PR #3197](https://github.com/Motoki0705/tennis-lab/pull/3197)

Swin-L・ViT-Lともworkspace 1 GiBと2 GiBの両方でbuildが失敗しました。同一ONNXと4件の再試行receiptのSHA-256を照合し、TRT16のparity・全件精度・速度は欠測として記録しました。比較表・Pareto図・代表画像・時系列診断が残っています。 [再試行の証拠](https://github.com/Motoki0705/tennis-lab/blob/3a1e5802f72e90ec12a0d9c5a1160ebe853b8e03/knowledge/runs/run-meiji-codetr-dinov3-detection/trt-ws2-evidence.json)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}