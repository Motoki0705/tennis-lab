# 実験一覧

| 実験IDと記録へのリンク | 仮説ID | 変更 | 主指標とbaselineとの差 | 判定 |
|---|---|---|---|---|
| [E001](experiments/E001.md) 全長特徴抽出の smoke（S0・S1） | なし（前提） | 分割 prefill（chunk 1024）と一括の比較 | S1 で cosine 平均 0.666、QSA の選択一致率 0.872 | 未決（`s1diag` で切り分け中） |
| [E002](experiments/E002.md) FM の本番学習と評価 | H001・H002 | 凍結 Qwen4 の全長特徴で FM を 32 万更新し、最終 EMA・seed 0 を val 44 例で評価 | 未 | 実行中 |
