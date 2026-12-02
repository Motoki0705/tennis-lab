[draft PR #3256](https://github.com/Motoki0705/tennis-lab/pull/3256) にrubric v2と旧版72件の再採点結果を反映しました。公開HEADは `26e01aad231a47c56bf323150d8e571c9b5afbfc`、rubric v2本文のSHA-256は `745503add47de3a313afa3823ea077e48a6b398a68fe9be2ef05ca43afa9044b` です。

| 旧版の同一標本 | v1 | v2 |
| --- | ---: | ---: |
| 少数クラス軸の一致 | 39／72 | 69／72 |
| 8軸の一致 | 470／576 | 498／576 |
| 必須ゲートの一致 | 352／360 | 345／360 |
| 採用標本の重大欠陥 | 10件 | 9件 |
| 固定標本の正確性 | 6／48 | 6／48 |

少数クラス軸は53件で両者が適用外とし、数値で採点した19件のうち16件で一致しました。一次資料の再照合で、`05db8` は出典が返球方針を支持するため重大欠陥から外し、`6bb0e` は計時の開始条件が本文と台帳に欠けるため保持をfailに訂正しました。 [knowledge記録](https://github.com/Motoki0705/tennis-lab/blob/26e01aad231a47c56bf323150d8e571c9b5afbfc/knowledge/nodes/event_vlm/000005-run-i3149-domain-corpus-review.md#旧版を-rubric-v2-で再採点した結果)

判定役12セッションの使用量は入力6,642,076・cache除外入力1,077,916・出力376,083 tokenで、上限内でした。統合担当の完了済み2ターンは別集計で入力94,589,748・cache除外入力1,436,468・出力382,014 tokenでした。

関連pytest 47件（追加5件）、knowledge検証、pre-commit、push前の規約テスト223件（315.88秒）が通過し、PR CIの起動を確認しました。固定48件と重複しない新規24件を使う比較手順は準備済みです。round 2の開始に必要な改修版の名前と5 manifestのSHA-256を親から受け取る段階です。 [PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46878411502)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}