Co-DINO Swin-LとViT-Lの公式重みを取得し、SHA-256を固定しました。推論adapterと `accuracy`・`speed`・`export`・`build` の入口を、`codex/parent-2702-issue-2702-primary` の `3d3bb4bc27fe284b0f42eff8caac8489123073e4` にコミットしました。

| モデル | バイト数 | 全パラメータ数 | SHA-256 | 配布元 |
|---|---:|---:|---|---|
| Swin-L | 2,830,384,110 | 235,471,769 | `bc36a67f964099d7e05ddc208dcec9c26dda87d3140382c513f184a34dde65a6` | [著者配布](https://drive.google.com/file/d/1ffDz9lGNAjEF7iXzINZezZ4alx6S0KcO/view) |
| ViT-L | 2,934,763,233 | 365,367,657 | `733d2ccde180a55151a68a6cab7c9f42b117d24d38d6197b37caf3189243256c` | [著者配布](https://huggingface.co/zongzhuofan/co-detr-vit-large-coco) |

両方とも著者の公開配布からローカル研究評価に使用します。Swin-L重みの本番利用・再配布の許諾は未確認です。ViT-Lの配布カードはApache-2.0を明記しており、学習データ由来の権利確認は採用時に残ります。[資産・利用条件・再現コマンド](https://github.com/Motoki0705/tennis-lab/blob/3d3bb4bc27fe284b0f42eff8caac8489123073e4/knowledge/runs/run-meiji-codetr-dinov3-detection/CODINO.md)

隔離targetでMMCVのCUDA forwardとCPU Soft-NMSをビルドしました。重みなしのCPU診断で両モデルのquery出力が有限であることを確認し、元画像座標への復元、人物抽出、空検出、バッチ順序を含む関連テスト51件とpre-commitが通りました。固定96画像のB=1・B=2の順序ハッシュも既存契約と一致しました。

実フレームのCPU照合とB=1のONNX exportはローカル実行枠待ちです。共有GPU queueには各モデル4枚のPT16 smokeを投入しました。結果を受けて速度・VRAM・出力を確認し、全件計測の所要を見積もります。規約テストも実行枠待ちのため、pushとready PR作成は保留中です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203854848164041309_2026-12-01T17-12-31-835958690Z_1281618_i2702-codino-swin-l-pt16-smoke.job","0-8203854847732088326_2026-12-01T17-12-32-267911673Z_1282067_i2702-codino-vit-l-pt16-smoke.job"]}}