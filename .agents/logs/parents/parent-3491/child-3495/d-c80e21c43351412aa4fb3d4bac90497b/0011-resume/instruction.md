# E012 の val での独立再現

E012 の結果を親が確認しました。train で `adopt: true` になり、この研究の採用候補にしました。

次は、val での独立した再現です。**判定の条件は、val を見る前に研究記録へ事前登録しました。** 記録 branch `codex/research-3491-records` の commit `70ae41dbc64c36778e943f4785361b1d2bd99fbf`、`knowledge/research/match-sequence-confirmation/experiments/E012.md` の「val での再現の判定」の節です。最初に読んでください。

## やること

1. HEAD `d181425fe286e4f97dfaca7537799ee08d66fa56` の全部を有効にした設定のまま、コードを変えずに実行してください。
2. baseline：main の固定の評価の入口で、両モード・`--split val` を測り、`baseline.md` の val の値と一致することを確かめてください。
3. 候補：同じコマンドで、両モード・`--split val`・全14条件を測り、各モードで `compare` を実行してください。**val の採点は、この1回だけにしてください。** 途中で失敗した場合は、採点の前に止まったのか後に止まったのかを報告し、再実行の前に `needs_parent` で返してください。
4. 事前登録の4つの条件それぞれについて、満たしたかどうかを数値で示してください。
5. E008 の着地の規則（`DETAILED_SERVICE_LINE_ERROR_M`）が val で効いた点があれば、その点と正誤を示してください。
6. 新しく確定した点、保留に変わった点、誤確定（あれば）を、val の点ごとに一覧にしてください。

## 条件

- **コードと設定を変えないでください。** 結果が悪くても、val を見て直すことはしません。
- test の点の値・採点・保留の理由は、ファイルにもログにも出さないでください。
- 長い実行は `tl parent-local-jobs start` で独立ジョブにし、`waiting: local` で返してください。
- 出力を commit して push し、報告して `state: "done"` で返してください。
