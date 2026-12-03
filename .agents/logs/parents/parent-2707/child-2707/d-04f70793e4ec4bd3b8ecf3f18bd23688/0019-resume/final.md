`7620db7dc99cdadfe03d2a0e1bd8029d1dd400d9` を push し、同じ HEAD の CPU CI を起動しました。 [CPU CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46920709934)

#2363 の保存済み標準追跡を共通6 clip・24系列で再採点しました。映像24本の SHA-256、96件の artifact ID、追跡行と元検出のフレーム対応を照合し、GSI補間を除外しました。 [比較結果](https://github.com/Motoki0705/tennis-lab/blob/7054a2586e41e61960fcb3b758ce6098cc987dfe/knowledge/runs/run-meiji-temporal-detr-detection/RESULTS.md%23%E6%A8%99%E6%BA%96%E7%B5%8C%E8%B7%AF%E3%81%A8%E3%81%AE%E3%82%AB%E3%83%A1%E3%83%A9%E5%86%85id%E6%AF%94%E8%BC%83)

| 共通 score ≥0.50 | ID付き対応点 | ID switch／遷移 | 断片化／間隔 | ID一貫性 |
| --- | ---: | ---: | ---: | ---: |
| DINO TRT16＋標準追跡 | 25,017 | 30 / 24,666 | 228 / 24,894 | 90.32% |
| TAQ PT16 | 19,855 | 15 / 19,580 | 178 / 19,758 | 99.25% |
| MeMOTR PT16 | 5,539 | 3 / 5,150 | 332 / 5,482 | 90.74% |
| MeMOTR TRT16 | 5,546 | 3 / 5,155 | 334 / 5,489 | 90.93% |

TAQ のID一貫性は対応済み観測で標準経路より8.93ポイント高く、ID付き対応点は5,162点少なくなりました。

ID比較を `7054a2586e41e61960fcb3b758ce6098cc987dfe` にコミットしました。追加2件を含む24テストと pre-commit が成功しました。この HEAD での再採点と push 前規約検証を登録済みです。成功確認後に push し、ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T160556Z_3a90c62cc56a_temporal-standard-track-final-prepush"]}}