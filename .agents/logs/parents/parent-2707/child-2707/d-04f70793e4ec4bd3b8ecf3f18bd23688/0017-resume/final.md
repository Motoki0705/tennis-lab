PT16集計の `193ece37e1cacabb72fd18497caf92362975e34b` を push し、同じ HEAD の CPU CI を起動しました。push 前の規約テストは223件通過し、ナレッジ検証は846ノードでエラー0件でした。 [CPU CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46890883624)

**低 Recall を説明する配線の不整合は見つかりませんでした。** 公式前処理と24系列の媒体・reset・採点フレームの対応を照合し、悪化した系列で予測を前後15フレームまでずらしても大幅な回復はありませんでした。057/cam0 の新しい overlay では、遠方と手前の両方に選手が見える場面で、MeMOTR の共通閾値の出力が0件でした。 [24系列の比較・時刻ずれ検証・overlayの根拠](https://github.com/Motoki0705/tennis-lab/blob/bc1ca04bbf7678d91fee76ef695f2eb3ed1d2da7/knowledge/runs/run-meiji-temporal-detr-detection/RECALL_AUDIT.md)

| 標準 PT16 | 公式 Recall@0.50 | 共通 score ≥0.50 | 全 query |
| --- | ---: | ---: | ---: |
| TAQ-MOTR Mix | 74.89% | 75.96% | 98.26% |
| MeMOTR | 21.08% | 21.08% | 43.47% |

TAQの主な欠測要因は低スコアでした。MeMOTRでは26,276参照のうち14,855件に、全 query でも IoU ≥0.50 の箱がありませんでした。保存済み出力で確認できたため、原因調査用のGPUジョブは不要でした。

TAQ TRT16は2回の修正後も IoU P05 が0.975で、Pareto対象外と記録しました。MeMOTR TRT16は61連続フレームで IoU P05 0.988826、スコア誤差 P95 0.001613 の parity に合格し、統合後もエンジン・コード・receipt のハッシュが一致しました。 [TRT16の検証記録](https://github.com/Motoki0705/tennis-lab/blob/bc1ca04bbf7678d91fee76ef695f2eb3ed1d2da7/knowledge/runs/run-meiji-temporal-detr-detection/TRT16.md)

MeMOTR TRT16の全件評価と、13条件の速度再計測を投入しました。速度ジョブは全件採点の成功を確認してから正順・逆順で各1巡し、旧・新の負荷判定、stage wall、CUDA eventのモデル時間を記録します。実行HEADは `bc1ca04bbf7678d91fee76ef695f2eb3ed1d2da7` です。対象テストは50件通過・3件スキップ、pre-commitは通過しました。全件精度、bootstrap、再計測のParetoはジョブ結果待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203781207152396667_2026-12-02T13-39-52-847603332Z_1562341_i2707-memotr-trt16-stride1-accuracy.job","0-8203781206613398423_2026-12-02T13-39-53-386601576Z_1562419_i2707-paired-speed-repeat.job"]}}