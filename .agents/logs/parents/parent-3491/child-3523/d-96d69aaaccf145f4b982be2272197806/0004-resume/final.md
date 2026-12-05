PR #3527 の作業ブランチで、正式レビューの2件を修正しました。ローカル HEAD は `02ec869aa99317a907ec2fe41b25f5a0f8cb504a` です。

- `bb9df4694b0cf3032bc9cc474ba162f2e6a9cd57` で事前登録を schema 2 に更新し、`sequence_rules` の不一致と旧形式を評価入力の読み込み前に拒否しました。過去の登録は保存済みの原本を使用します。
- `02ec869aa99317a907ec2fe41b25f5a0f8cb504a` で候補が実際に使った接触の ID を保存し、表示位置は ID から元のイベントを引くようにしました。再測定で境界をまたぐサーブの参照と、参照が欠けた場合の PostgreSQL 保存拒否を回帰テストで確認しました。

最終 HEAD で変更範囲の184件が20.62秒で通過し、両コミットの pre-commit も通過しました。採点の照合、C21 の再生成、固定記録の確認、push 前の規約テストを投入済みです。結果を受け取り次第、修正前後の統計セルと点別の差を照合し、#3527 に push して証拠を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T064327Z_02f00fe2d9e8_i3523-review-e012-parity","20261205T064327Z_36695836b9bf_i3523-review-c21-bounded","20261205T064327Z_d023a6bebf87_i3523-review-c21-legacy","20261205T064327Z_381275feaa00_i3523-review-fixed-records","20261205T064327Z_0b7da1d6c6a5_i3523-review-c23-control","20261205T064327Z_ada88fc8e4bb_i3523-review-prepush"]}}