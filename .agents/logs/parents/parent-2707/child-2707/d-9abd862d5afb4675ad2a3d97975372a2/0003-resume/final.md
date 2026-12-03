TAQ-MOTR MixとMeMOTRの状態付きONNXをCPUで出力し、`origin/codex/parent-2707-issue-2707-assets` にpushしました。完全HEADは `8318f9afcef1c714f3b5447463338887ad50a505` です。同じHEADの[CPU CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46712969304)は起動済みです。

- **ONNX構成**はbatch 1・32 track枠・有効maskで固定しました。空状態から同じグラフを使い、容量超過はエラーにします。TAQは状態更新とフレーム推論を1グラフに収め、MeMOTRは公式lifecycleの前後でフレーム推論と状態更新の2グラフに分けました。ID管理とHungarian照合はホスト側に残しています。[構成と再現手順](https://github.com/Motoki0705/tennis-lab/blob/8318f9afcef1c714f3b5447463338887ad50a505/knowledge/runs/run-meiji-temporal-detr-detection/TRT16.md)
- **成果物**は両モデルの `grid-fp32`、`grid-fp16`、`plugin-fp16` です。MSDA v2のINT32形状・offsetを検査し、両FP16版の画像・decoder演算がFP16、MSDAと学習済み状態更新がFP32であることを確認しました。FP16型付きONNXは1モデル・1方式あたり約106–107 MiBです。[ONNX成果物](https://github.com/Motoki0705/tennis-lab/blob/8318f9afcef1c714f3b5447463338887ad50a505/outputs/asset-audit/onnx-ready)

### ORT CPU照合

Meiji `video_000/clip_003` `cam0` の元フレーム `0–5` で、GridSample版のORT CPU FP32とPT FP32を照合しました。両モデルとも、score 0.50以上のrawと公式trackが共通parity基準を満たし、欠落・追加は0件でした。track ID、離散状態、状態テンソルのshape・dtypeも一致し、非有限値は0件、ORTのリセット後再実行は全フィールドで完全一致しました。

| モデル | 全raw BBox差 最大 / P95（px） | 全raw score差 最大 / P95 | 公式track BBox差 最大 / P95（px） |
| --- | ---: | ---: | ---: |
| TAQ-MOTR Mix | 150.3301 / 0.00676 | 1.28e-4 / 3.21e-6 | 0.000519 / 0.000244 |
| MeMOTR | 0.09451 / 0.00189 | 7.66e-6 / 1.24e-7 | 0.000198 / 0.000179 |

TAQの最大値は、frame 1でscore約0.014の2 queryが入れ替わった箇所です。対応する2行を入れ替えて照合した最大差は0.00110 pxでした。浮動小数点の状態テンソルの最大差はTAQで3.82e-4、MeMOTRで3.58e-5です。receiptはコミット前の実行時ソースとONNXのSHA-256を保持しています。その後の変更はFP16 exportとreceiptの精度メタデータです。実人物の交差区間は未計測です。[TAQ receipt](https://github.com/Motoki0705/tennis-lab/blob/8318f9afcef1c714f3b5447463338887ad50a505/outputs/asset-audit/onnx-parity-v2/taq-motr-mix/parity.json) · [MeMOTR receipt](https://github.com/Motoki0705/tennis-lab/blob/8318f9afcef1c714f3b5447463338887ad50a505/outputs/asset-audit/onnx-parity-v2/memotr/parity.json)

テストは **14件成功、3件skip、5.51秒**。新規5件で容量超過、空状態からの更新、MSDA表現、FP16の型境界を確認しました。コミット時のhookはパス条件で対象外だったためruff・mypyを直接実行し、最終HEADのprepush規約テストも **1件成功、11.11秒** でした。

### GPU段階

承認後に使うコマンドを用意しました。PT16の6フレームsmokeは併走時のVRAM余裕を確認して `--resource half`、TensorRT Python APIでのengine構築とTRT16 smokeはtactic選択のため `--resource all` です。PT16の事前見積もりはTAQ **1–3 GiB、45–95 ms/frame**、MeMOTR **1.5–4.5 GiB、75–150 ms/frame**。engine構築はそれぞれ **2–8分、3–12分**、planはモデルあたり **0.1–0.25 GiB** の見積もりです。GPU・training queueは使用しておらず、TensorRTのparse・engine構築・PT16とのparityは未確認です。[GPUコマンド](https://github.com/Motoki0705/tennis-lab/blob/8318f9afcef1c714f3b5447463338887ad50a505/knowledge/runs/run-meiji-temporal-detr-detection/TRT16.md#L45)

感度条件はTAQ `1/-1`、MeMOTR `0.01/0/0.04` を **PT16・stride 1・全cohort** の推論時感度比較として固定しました。[ASSETS.md](https://github.com/Motoki0705/tennis-lab/blob/8318f9afcef1c714f3b5447463338887ad50a505/knowledge/runs/run-meiji-temporal-detr-detection/ASSETS.md#L29)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}