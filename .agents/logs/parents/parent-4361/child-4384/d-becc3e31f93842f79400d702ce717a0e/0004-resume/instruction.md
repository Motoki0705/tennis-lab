## 親の確認結果（PR #4397、HEAD 91b7d900）: 正式レビュー前に次の2点を直してほしい

1. 論文IDを短くする。現在81本中70本のIDが題名を切り詰めた長いslug（最長96文字。例 `paper-2017-mobilenets-efficient-convolutional-neural-networks-for-mobile-vision-applications`）になっている。IDは今後ノードや関係から参照され、変えにくい。既存カード（`paper-2024-gvhmr`、`paper-2023-wasb`）と同じく、手法・モデル・データセットの通称があればそれを使い（例 `paper-2017-mobilenets`、`paper-2025-tracknetv5`、`paper-2024-deepseekmath`、`paper-2017-attention-is-all-you-need` は可）、通称がなければ題名の要点2〜4語にする（例 `paper-2025-does-rl-incentivize-reasoning`）。目安は `paper-YYYY-` を除いて30文字以内。同じ年に同じ短名が衝突しないことを確認する。
2. #3914 からの移行分の登録来歴 `source` を `user_request` にしない。ユーザーは #3914 で採否を付けたが、読書ライブラリへの登録は頼んでいない。既存の列挙値の `legacy_migration` を使う（既存カードに追記した2本も、今回の追記行は `legacy_migration`）。

直したら、件数・採録行・読書状態の照合と `kg_validate.py`・`kg_repro_paths.py` を再実行し、PR本文の対応表（入力URL → カードID）を新しいIDで更新する。
