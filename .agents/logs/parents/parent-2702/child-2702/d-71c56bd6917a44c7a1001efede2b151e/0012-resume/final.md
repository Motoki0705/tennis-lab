Swin-L の TRT16 診断を2件投入しました。同じ B=1 ONNX、workspace 1 GiB で TensorRT の最適化レベル 3 と 0 を比較します。既存の 14 GiB VRAM・ホスト RAM ガードを適用し、各 build の上限を14分に設定しました。実行 HEAD は `effe8d1665be80d860579b23edb767af56b7fff1` です。結果を受け取ってから失敗箇所を確認します。追加の診断 build 枠は2件です。

CPU 側では39条件の比較表、2指標の Pareto 図、保存予測がある10条件の診断、改善・悪化各2例の横並び overlay を作成しました。保存予測を再採点し、既存の計測記録との Recall 一致と成果物の SHA-256 を確認しました。関連テストは74件通過しました。 [比較と診断の記録](https://github.com/Motoki0705/tennis-lab/blob/effe8d1665be80d860579b23edb767af56b7fff1/knowledge/runs/run-meiji-codetr-dinov3-detection/COMPARISON.md)

Co-DINO の両モデルは Recall@0.50/0.75 を伸ばし、B=1 の stage wall P50 は Swin-L が 618.92 ms、ViT-L が 1,200.13 ms でした。#2636 の `clip_004/cam3` のフレーム282では両モデルが疑似BBox 4件すべてに一致し、`clip_028/cam3` のフレーム641では既存候補と同じ1件が欠測しました。追跡・3Dへの効果は未検証です。

[PR #3197](https://github.com/Motoki0705/tennis-lab/pull/3197) の本文に実行条件と検証結果を追記しました。診断コードはローカルにコミット済みです。比較成果のコミットと push は、queue の実行 HEAD を固定するため診断結果の受領後に行います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203832642460434325_2026-12-01T23-22-37-539565674Z_163176_i2702-codino-swin-l-trt-verbose-level3.job","0-8203832642178799178_2026-12-01T23-22-37-821200821Z_163214_i2702-codino-swin-l-trt-verbose-level0.job"]}}