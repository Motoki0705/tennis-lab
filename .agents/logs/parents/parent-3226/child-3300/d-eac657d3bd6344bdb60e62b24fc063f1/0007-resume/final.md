CPUノードとscene exportをワーカープロセスで実行する差分を作成しました。既定は4ワーカーです。主プロセスが推論・成果物の採用・進捗更新を担当します。単体試験で、CPU処理と別クリップの推論が重なること、1・4ワーカーでartifact参照とNPZ・metadataがバイト一致することを確認しました。ruff・mypyも通過しました。

| 固定7本の推定wall | 秒 |
|---|---:|
| 逐次 | 6,203.63 |
| 今回の範囲で4ワーカー | 4,869.01 |
| C1の4ワーカー模擬 | 3,677 |

短縮見込みは **1,334.62秒（21.5%）** です。C1との差は主に、DINO・ViTPoseの前後処理とS1配置が今回の範囲では主プロセスに残るためです。プロセス起動や採用時の追加検証は見積もりに含めていません。 [#3300の見積もりと検証記録](https://github.com/Motoki0705/tennis-lab/issues/3300#issuecomment-7364855905)

関連回帰試験と、本番レシピのCPUノードがプロセスへ渡せることの確認をローカルjobに登録しました。差分は `codex/parent-3226-issue-3300-primary` の作業ツリーにあり、現HEADは `04e1efec953e12af5eed14c813a63870e04bc89c` です。コミットとPRは未作成です。実データのバイト比較・wall・ピークRSSの計測は #3321 のマージ確認後に行います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T015219Z_d7002509257b_i3300-cpu-worker-regressions","20261203T015305Z_d1938d2f49a7_i3300-production-declarations"]}}