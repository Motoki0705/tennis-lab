固定7本のE2Eは **6,735.94秒 → 5,102.81秒（24.2%短縮）** でした。標準は5,966.23秒 → 4,422.98秒、多視点は769.71秒 → 679.82秒です。結果を `run-i3304-fixed-seven-e2e` に記録し、指定ブランチへpushしました。 [実験レポート](https://github.com/Motoki0705/tennis-lab/blob/fcde20cf41a1d5a79b914888f4387200fe3761ad/knowledge/runs/run-i3304-fixed-seven-e2e/README.md)

| C1の改善後模擬との差 | 秒 |
|---|---:|
| 標準の実測 − 模擬 | +1,529.19 |
| 多視点の実測 − 多視点単独の模擬 | +429.36 |
| 標準完了後に多視点を始める順序の寄与（模擬上） | +194.70 |
| 合計 | **+2,153.24** |

改善後の標準では、GPUモデルのspanは重複込みで6,747.87秒、時間軸で合併すると3,419.48秒でした。モデルspan外の898.44秒のうち、NVML利用率が0%だったのは779.89秒です。この間に特定できた主な処理は、三角測量98.42秒、公開用の入力署名95.52秒、身体配置88.20秒でした。GPUカーネルの直接計時は未実施です。 [span・NVMLの集計](https://github.com/Motoki0705/tennis-lab/blob/fcde20cf41a1d5a79b914888f4387200fe3761ad/knowledge/runs/run-i3304-fixed-seven-e2e/span-decomposition.json)

| 同値性の照合 | 結果 |
|---|---|
| 配列全体 | 4,698組中4,541組がバイト一致。完全一致を求めた4,215組は全件一致 |
| 標準の選手三角測量 | 有効5点が1 µmを超過。最大 **1.072884 µm**。超過点の変化成分は1〜3 ULP。mask・inlier・棄却理由・選手ID・割当は一致 |
| 標準S1・scene | 最大0.004165 mm・0.009261 mm。いずれも1 mm以内 |
| 多視点の最終ストア・書き出し | 1,184組すべてバイト一致 |
| CLIP-ReID | 観測10行に差。最大絶対差2.98e-8。追跡・選別・対応付けのIDと割当は完全一致 |
| 成果物ID・execution key | 441組を全件照合。正規化後に残る実装指紋や依存参照などの差を一覧化 |

完全HEADは `fcde20cf41a1d5a79b914888f4387200fe3761ad`。push前の規約テスト188件、knowledgeの採番・summary・再現パス検査は通過しました。同じHEADのKnowledge CIは起動済みです。 [#3304の証拠](https://github.com/Motoki0705/tennis-lab/issues/3304#issuecomment-7396651913) · [Knowledge CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47235224202)

三角測量の5点の超過について、人間の受入判断が残っています。記録PRは判定待ちです。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}