[#3428](https://github.com/Motoki0705/tennis-lab/pull/3428) をレビュー可能な状態で作成しました。ブランチは `codex/parent-2748-issue-3390-primary`、完全 HEAD は `89dd9d05fcea6a526cf7e5545491121f059efc9d` です。

固定 test は9条件を1回採点しました。全条件で誤確定・停止は0件でした。ID・root と手首は正しい確定を増やしましたが、必須化の事前基準には届きませんでした。サービス順・チェンジサイド・ゲーム内点数の連続性は、解除すると正しい確定が減ったため維持します。詳細 SMPL 姿勢は、今回の下流推論で固有の観測を定義できず、測定を見送りました。 [比較結果と再現手順](https://github.com/Motoki0705/tennis-lab/blob/89dd9d05fcea6a526cf7e5545491121f059efc9d/knowledge/runs/run-i3390-match-sequence-ablation/README.md)

C18 対照の正規化出力は既存記録と一致しました。単体87件、push 前の規約テスト287件、pre-commit、knowledge 検証が通過しています。GitHub の CI と Knowledge library は実行中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}