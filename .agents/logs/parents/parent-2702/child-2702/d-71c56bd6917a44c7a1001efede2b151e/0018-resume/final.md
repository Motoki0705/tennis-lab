両モデルの TRT16 診断計測で、6,844画像・採点対象26,276件と、固定順序の速度300反復を確認しました。同じ stage wall P50/P95 で、Swin-L は PT16 の618.92/653.38 msから TRT16 の910.62/993.84 msへ、ViT-L は1,200.13/1,254.66 msから1,013.35/1,120.41 msへ変化しました。 [比較記録](https://github.com/Motoki0705/tennis-lab/blob/b14791bb530ee8c7bb65f3cb89d82da8845f104c/knowledge/runs/run-meiji-codetr-dinov3-detection/COMPARISON.md)

DINOv3 7B は12月2日の選択肢 B に従い、PT16・TRT16 ともローカル VRAM 容量超過による欠測に確定しました。 [DINOv3 の判定根拠](https://github.com/Motoki0705/tennis-lab/blob/b14791bb530ee8c7bb65f3cb89d82da8845f104c/knowledge/runs/run-meiji-codetr-dinov3-detection/DINOV3.md)

全行と score ≥0.50 の parity 照合、診断点付き Pareto 図の再生成を CPU ジョブで開始しました。実行 HEAD は `b14791bb530ee8c7bb65f3cb89d82da8845f104c` で、関連テスト132件と pre-commit は通過済みです。 [PR #3197](https://github.com/Motoki0705/tennis-lab/pull/3197)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T044254Z_b8ecf3520f4b_codino-trt16-full-cohort-compare"]}}