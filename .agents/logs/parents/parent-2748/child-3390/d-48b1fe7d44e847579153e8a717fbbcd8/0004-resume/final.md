固定 test は全9条件を1回採点し、C18 対照は開発・固定評価とも正規化後の出力が既存記録と一致しました。全条件で誤確定・停止は0件でした。

ID・root と手首は正しい確定を増やしましたが、必須化の事前基準は未達でした。サービス順・チェンジサイド・ゲーム内点数の連続性は、解除すると正しい確定が減ったため維持します。詳細 SMPL 姿勢は、今回の下流推論で固有の観測を定義できず、測定を見送りました。

結果と診断の前後状態を [knowledge の記録](https://github.com/Motoki0705/tennis-lab/blob/89dd9d05fcea6a526cf7e5545491121f059efc9d/knowledge/runs/run-i3390-match-sequence-ablation/README.md) にまとめ、`89dd9d05fcea6a526cf7e5545491121f059efc9d` にコミットしました。単体テスト87件、集計のバイト一致、knowledge 検証を確認済みです。push 前の規約テストを投入しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T125746Z_e1000c4be503_c19-prepush"]}}