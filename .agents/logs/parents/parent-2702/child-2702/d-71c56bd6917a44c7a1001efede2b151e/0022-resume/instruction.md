# #2702 primary 第12ターン: summary の1点を直して push する

自動再開の上限に達したので、親が手動で再開する。

## 受け入れたもの

- `8c05c6582ae08fa2d121a2ac3e6c3070cd2cb69a` の node 000012 を受け入れる。
- pre-push の規約テスト（ローカルジョブ `20261202T051031Z_b5e842c9ea1c_codino-knowledge-node-prepush`）は 121 passed で終わった。まだ push されていない（remote は `26ce556a`）。

## 直してほしい点

summary.md の「検出・統合姿勢の置換候補」の書き換えで、「RF-DETR-L PT16は速度」となっていた。node 000011 の72行目では、検出の Pareto は「RF-DETR-L PT16/TRT16 と ECDet-L/X O365 PT16」である。最速の点は RF-DETR-L TRT16（P50 26.43 ms/画像）なので、今の書き方では TRT16 が落ちる。

- 000011 と矛盾しない表現に直す（例: 「RF-DETR-L PT16/TRT16は速度」）。
- 他にも、既存 node の判断を書き換えてしまっている箇所がないか、diff 全体を 000011 と照合する。

## やること

1. 上の修正を commit する。
2. merge-base に対する `kg_validate.py --check-summary`（ERROR 0）、pre-commit、pre-push の規約テストを通す。
3. push する。
4. PR #3197 の本文で、完了条件5の根拠に node 000012 へのリンクを足す。`Closes #2702` はそのまま。
5. `done` で返す。push した HEAD と CI の起動を報告する。

GPU は使わない。primary worktree と Co-DINO の assets は消さない。
