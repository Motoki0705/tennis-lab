# 研究の現在地

- 研究issue: #3277（合意 2026-12-03、固定条件は本文「指標」以下）。研究ループの子: #3308。評価の準備の子: #3307。
- 取り込み中の成果: なし。
- 記録branch: `codex/research-meiji-player-gap-heading`。draft PR は本ファイルを含むPR。
  - #3308 の `primary` への予約は、依存先 #3307 にPRが無いため拒否された（2026-12-03）。#3307 のmerge後に予約する。
- 現在のbest: なし。v6 validation の baseline は #3307 で測定中。#2743 の v5 での値は参考として [run記録](../../runs/run-meiji-player-motion-ablation/README.md) にある。
- 実行中: #3307 `primary`（Sol、評価の準備。v6 用の再生・採点の入口、v5 parity、v6 validation の baseline）。
- 次の一手: #3307 のmerge後に評価コマンドと baseline を #3277 本文と本ファイルに転記する。v6 baseline の欠落と急変の内訳を見て、H001〜H006 から最初の実験を選ぶ。開始時の外部知識調査も行う。
- 予算: 実験15件・3週間（2026-12-23 まで）・並列3、GPU 0。消費は実験0件。評価の準備は予算に数えない（固定条件の準備のため）。
- 停止判定: 継続（予算到達か人間の停止まで）。

## 最終testの事前登録

- 未登録。探索の最後に、候補の実験ID・実行commit・採否規則・評価コマンドを書いてcommitする。
