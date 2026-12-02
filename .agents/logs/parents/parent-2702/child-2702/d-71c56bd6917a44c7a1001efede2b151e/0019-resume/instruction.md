# #2702 primary 第9ターン: CPU 照合ジョブの結果を受けて、第8ターンを最後まで進める

自動再開の上限に達したので、親が手動で再開する。

## 今の状態

- ローカル CPU ジョブ `20261202T044254Z_b8ecf3520f4b_codino-trt16-full-cohort-compare` は exit 0 で終わった（所要 93 秒）。
  - ログでは、全12条件が "Verified and diagnosed" になっている。この12条件には、Co-DINO 両モデルの PT16・TRT16 が含まれる。
  - 結果は、ジョブの出力と completion.json で照合して受け取る。
- worktree には、未 commit の CODINO.md と COMPARISON.md の変更が残っている。これは前のターンの作業途中のものなので、そのまま続ける。

## やること

第8ターンの指示の残りを、最後まで進める。

1. 照合の結果から、変換の不具合なのか、低 score 行の揺らぎなのかを判断する。全行と score ≥0.50 の両方の指標を根拠にして、CODINO.md と COMPARISON.md に書く。
2. 表と Pareto 図に「TRT16（parity 不合格・診断点）」を載せ、frontier からは外す。Swin-L の TRT16 が PT16 より遅いこと（stage wall P50 910.62 ms 対 618.92 ms）も事実として記録する。
3. 仕上げとして、次の順に進める。
   1. hash 付きで knowledge に記録する。
   2. commit・push する。
   3. 関連テスト、pre-commit、pre-push の規約テストを通す。
   4. 既存の結果と標準経路が変わっていないことを確かめる。
   5. PR #3197 の本文を更新し、`Closes #2702` にして ready にする。
4. `done` で返す。最終報告の書き方は第8ターンと同じ。

GPU は使わない。primary worktree と Co-DINO の assets は消さない。
