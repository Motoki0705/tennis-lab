# #2831 引継ぎ: PR #2828 を子Issueの成果PRにする

親 #2741 は単独Issueから親Issueへ移行した（正式レビューに対象Issueを閉じるPRが要るため）。4view・4fold LOCOの評価基盤と来歴監査は子 #2831 になった。

前任の担当（#2741の自己作業、終了済み）が branch `codex/parent-2741-issue-2741-eval` で PR #2828 を作った。担当ごとに専用branchが要るため、このworktreeのbranchは前任の検証済みHEAD `48a841dbdc570152eb17e5dcfb2d46a1c9e30205` から作ってある。コードはこのHEADから変えない。

## やること

1. #2831 の本文（目的・範囲・Acceptance checklist）を読み、PR #2828 の差分・本文が対応していることを確かめる。来歴監査の結論（55/14 clipの扱い、球ラベルを使わない共通幾何で69/69 clipが受入、警告の4 clipとclip_012）がPR本文に記されているか確かめ、無ければ追記する。
2. このbranchをpushし、PR #2828 と同じ内容のready PRを作る。本文はPR #2828 の本文（1.の追記を含む）を使い、`Refs #2741` を `Closes #2831`（親 #2741）に変え、「PR #2828 を担当移行のため置き換える」旨を1行加える。PR #2828 は親が閉じるので操作しない。
3. mainとの競合の有無を確認する。競合があればこのbranchでmainを取り込んで解消し、関連テストとpre-commitを通してpushする。競合がなければ追加のcommitはしない。
4. 同じ親の PR #2826（#2830、未マージ）も `src/tennis_scene/evaluation/ball3d/bundle.py`・`contracts.py` を変えている（`ViewInput.points` を `BallPointsV4` にし、v4/v5 storeの読み分けを追加）。このPRと衝突する箇所と、どちらが先にマージされた場合に何を直す必要があるかを報告する。このターンでは #2826 の変更を取り込まない。

## 受け渡し

PR番号・完全なHEAD・確認結果・#2826との衝突の見込みを報告し、PR CI完了前に `state: "done"` を返す。正式レビューは親が依頼する。
