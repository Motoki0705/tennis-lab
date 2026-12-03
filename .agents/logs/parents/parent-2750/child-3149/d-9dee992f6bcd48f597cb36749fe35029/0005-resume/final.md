旧版 `curated-3146-v2-r1` の同じ72件をrubric v2で二重採点し、一次資料による裁定を完了しました。rubric本文のSHA-256は `745503add47de3a313afa3823ea077e48a6b398a68fe9be2ef05ca43afa9044b` です。

| 指標 | v1 | v2 |
| --- | ---: | ---: |
| 少数クラス軸の一致 | 39／72 | 69／72 |
| 8軸の一致 | 470／576 | 498／576 |
| 必須ゲートの一致 | 352／360 | 345／360 |
| 採用標本のゲート違反 | 延べ11件 | 延べ9件 |
| 固定標本の正確性 | 6／48 | 6／48 |

少数クラス軸は53件で両者が適用外とし、残る19件のうち16件で評点が一致しました。評価汚染ゲートの不一致12件は、判定役が参照できた集計情報の扱いによるもので、裁定では固定評価資産と個別の出典来歴を照合しました。

旧裁定を2件訂正しました。`05db8` の返球方針はJSTA本文が支持しており、重大欠陥から外しました。`6bb0e` は研究で使った計時の開始条件が本文と台帳に欠けており、保持をfailにしました。重大欠陥は9件で、正確性の通過件数は同じでも内訳が変わりました。 [knowledge記録](https://github.com/Motoki0705/tennis-lab/blob/26e01aad231a47c56bf323150d8e571c9b5afbfc/knowledge/nodes/event_vlm/000005-run-i3149-domain-corpus-review.md)

判定役12セッションの実測は入力6,642,076、cache除外入力1,077,916、出力376,083 tokenで、上限内でした。統合担当のrubric固定・実装の使用量は別集計で記録しました。round 2の固定48件と新規24件を使う比較手順は準備済みです。

ローカルHEAD `26e01aad231a47c56bf323150d8e571c9b5afbfc` で関連pytest 47件（追加5件）とknowledge検証が通過し、再採点レポートと比較結果のSHA-256も再現しました。実装コミットのpre-commitは通過済みです。push前の規約テストを登録したので、通過後に [draft PR #3256](https://github.com/Motoki0705/tennis-lab/pull/3256) を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T115913Z_9009358bb477_corpus-review-v2-baseline-prepush"]}}