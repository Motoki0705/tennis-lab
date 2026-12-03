#3085 の実装を push し、ready PR を作成しました。[PR #3120](https://github.com/Motoki0705/tennis-lab/pull/3120)

- ブランチ `codex/parent-3081-issue-3085-primary`
- HEAD `2741ea7182b1b9ac8eeb204b0e2831af78703d5c`

空ルートからの構築は **509 秒**、再実行は **22 秒**でした。LSF ジョブ 3414 で、A100 上の FP32・BF16 演算、両 CUDA 拡張の順伝播・逆伝播、動画入出力、Lightning の学習 1 ステップが通りました。試験用ルートは削除し、通常ルートの GitHub origin と仮想環境の参照先を確認しました。[実機ログ](https://github.com/Motoki0705/tennis-lab/issues/3085#issuecomment-7305817756)

対象 pytest 7 件、pre-commit、最終 HEAD の push 前規約テスト 116 件が通過しました。GitHub CI は起動済みです。[CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/46660671710)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}