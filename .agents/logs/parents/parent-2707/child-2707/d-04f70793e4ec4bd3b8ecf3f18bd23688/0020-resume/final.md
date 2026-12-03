[PR #3291](https://github.com/Motoki0705/tennis-lab/pull/3291) を ready で作成しました。対象は `main`、HEAD は `7054a2586e41e61960fcb3b758ce6098cc987dfe` です。本文に `Closes #2707` を入れ、同じ HEAD の CPU CI を起動しました。 [CPU CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46923295843)

最終 HEAD での標準追跡の再採点は11.80秒で、コミット済みJSONとバイト単位で一致しました。追加2件を含む24テスト、pre-commit、push前の規約テスト223件が成功し、knowledge 846ノードの検証はエラー・警告ともに0件でした。

PR本文では、完了条件を以下の根拠に対応付けました。

| 完了条件 | 根拠 |
| --- | --- |
| 全体・難例の検出品質、欠測・復帰、時系列設定の感度 | [比較結果](https://github.com/Motoki0705/tennis-lab/blob/7054a2586e41e61960fcb3b758ce6098cc987dfe/knowledge/runs/run-meiji-temporal-detr-detection/RESULTS.md) |
| 4系列の公開資産と実行可否 | [資産・利用条件](https://github.com/Motoki0705/tennis-lab/blob/7054a2586e41e61960fcb3b758ce6098cc987dfe/knowledge/runs/run-meiji-temporal-detr-detection/ASSETS.md) |
| 6 clipの連続入力、decoderとtrackの採点、再現手順 | [実験手順と成果物](https://github.com/Motoki0705/tennis-lab/blob/7054a2586e41e61960fcb3b758ce6098cc987dfe/knowledge/runs/run-meiji-temporal-detr-detection/README.md) |
| 速度・VRAM・Pareto、ID比較、下流接続 | [速度とPareto](https://github.com/Motoki0705/tennis-lab/blob/7054a2586e41e61960fcb3b758ce6098cc987dfe/knowledge/runs/run-meiji-temporal-detr-detection/followup/pareto.json) · [標準追跡とのID比較](https://github.com/Motoki0705/tennis-lab/blob/7054a2586e41e61960fcb3b758ce6098cc987dfe/knowledge/runs/run-meiji-temporal-detr-detection/followup/standard-track-identity.json) · [下流接続](https://github.com/Motoki0705/tennis-lab/blob/7054a2586e41e61960fcb3b758ce6098cc987dfe/knowledge/runs/run-meiji-temporal-detr-detection/TENNIS_SCENE.md) |

共通閾値で、TAQ のID一貫性は対応済み観測上で標準経路より8.93ポイント高く、ID付き対応点は5,162点少なくなりました。検出精度は共通母集団のRecallで判定し、TAQ・MeMOTRとも全体で劣後しました。

TAQ TRT16の除外、Co-DINO ViT-Lのwall値の参考扱い、3D置換の見送りは、人間が見直せる判断としてPRに明記しました。ARUDet・MotionDETRは公開資産不足で未実測です。同一学習条件での時系列情報の寄与と、3D再構成への効果は未検証です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}