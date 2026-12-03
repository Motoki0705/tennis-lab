6,844画像の全件照合で、score ≥0.50 に絞ると両モデルの欠測率・余剰率は1%未満になりました。IoU P05 は Swin-L が0.94160、ViT-L が0.94665で、両方とも基準の0.98を下回りました。高スコアでも位置差が残るため、変換 parity 不合格と判定しました。原因となる演算は未特定です。 [全件照合の証拠](https://github.com/Motoki0705/tennis-lab/blob/26ce556ada5a006bc868172f0e5609a1446298a3/knowledge/runs/run-meiji-codetr-dinov3-detection/comparison/trt16-full-cohort-evidence.json)

同じ stage wall P50 で Swin-L は618.92 msから910.62 msへ、ViT-L は1,200.13 msから1,013.35 msへ変化しました。両 TRT16 を表と図に診断点として掲載し、frontier から外しました。DINOv3 7B は選択肢 B に従い、両条件を欠測としました。 [最終比較記録](https://github.com/Motoki0705/tennis-lab/blob/26ce556ada5a006bc868172f0e5609a1446298a3/knowledge/runs/run-meiji-codetr-dinov3-detection/COMPARISON.md)

成果物のハッシュを照合し、既存比較と標準経路に差分がないことを確認しました。関連テスト132件が通過し、最終版を `26ce556ada5a006bc868172f0e5609a1446298a3` にコミットしました。pre-push 規約テストの結果を確認後に push し、PR 本文と `Closes #2702` を更新します。 [PR #3197](https://github.com/Motoki0705/tennis-lab/pull/3197)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T045720Z_cfd91a711054_codino-final-comparison-prepush"]}}