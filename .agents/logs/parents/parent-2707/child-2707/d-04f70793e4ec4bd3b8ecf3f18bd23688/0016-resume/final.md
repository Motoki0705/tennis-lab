PT16の精度7ジョブと速度1ジョブが完了しました。6 clip・24系列の6,844採点画像と26,276疑似BBoxを再採点し、全7条件の予測・track・sidecarのSHA-256を照合しました。 [結果と再現手順](https://github.com/Motoki0705/tennis-lab/blob/193ece37e1cacabb72fd18497caf92362975e34b/knowledge/runs/run-meiji-temporal-detr-detection/RESULTS.md) · [ジョブ・receipt・予測のSHA-256](https://github.com/Motoki0705/tennis-lab/blob/193ece37e1cacabb72fd18497caf92362975e34b/knowledge/runs/run-meiji-temporal-detr-detection/pt16/pt16-evidence.json)

| 標準条件の検出出力 | 公式 Recall@0.50 / @0.75 | 共通 score ≥0.50 Recall@0.50 / @0.75 | 共通 小人物 Recall@0.50 |
| --- | ---: | ---: | ---: |
| Co-DINO ViT-L PT16 | 99.14% / 49.93% | 97.71% / 48.72% | 96.49% |
| TAQ-MOTR Mix PT16 | 74.89% / 17.10% | 75.96% / 17.46% | 85.66% |
| MeMOTR PT16 | 21.08% / 7.59% | 21.08% / 7.59% | 19.50% |

ペア付きクラスターブートストラップでは、全7条件の decoder・native track が両スコア条件の全体Recallで劣後しました。共通閾値でのTAQの一部の遮蔽・交差・重なりは保留です。TAQのQPN −1は標準比で共通decoder Recall@0.50が **+8.63 pp**（95%区間 +1.77〜+15.98）でした。 [全条件表と時間・ID診断](https://github.com/Motoki0705/tennis-lab/blob/193ece37e1cacabb72fd18497caf92362975e34b/knowledge/runs/run-meiji-temporal-detr-detection/pt16/comparison.csv)

Co-DINOの同一ジョブ速度計測も完了しました。Swin-Lは定常P50 **672.37 ms/frame**・NVML増分 **4.56 GiB**、ViT-Lは **1,331.64 ms/frame**・**10.05 GiB**でした。再測定後も全12条件で外部CPU負荷が続き、事前基準により **Paretoの適格点は0件**です。速度の優劣を判定するには、CPU負荷を抑えた時間帯での再計測が必要です。時系列TRT16の全件比較と下流3D評価は未実施です。 [速度・VRAM・除外根拠](https://github.com/Motoki0705/tennis-lab/blob/193ece37e1cacabb72fd18497caf92362975e34b/knowledge/runs/run-meiji-temporal-detr-detection/pt16/pareto.json)

004/cam3と028/cam3の6面overlayを各25連続フレームで生成し、中心フレームを目視しました。 [動画の保存先とSHA-256](https://github.com/Motoki0705/tennis-lab/blob/193ece37e1cacabb72fd18497caf92362975e34b/knowledge/runs/run-meiji-temporal-detr-detection/pt16/record.json)

`codex/parent-2707-issue-2707-primary` のHEADは `193ece37e1cacabb72fd18497caf92362975e34b` です。#2702の既存ナレッジを参照するため、同PRを含む `origin/main` を取り込みました。対象テストは44件通過・3件スキップ、pre-commitのruff・mypyは通過しました。規約テストとナレッジ検証を起動済みで、pushはその結果待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T130431Z_4d0140483082_temporal-pt16-results-prepush"]}}