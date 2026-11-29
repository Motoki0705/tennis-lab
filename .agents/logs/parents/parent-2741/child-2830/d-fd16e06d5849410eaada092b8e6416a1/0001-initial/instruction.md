# #2830 引継ぎ: PR #2826 を子Issueの成果PRにする

親 #2741 は単独Issueから親Issueへ移行した（正式レビューに対象Issueを閉じるPRが要るため）。観測選択strategyの実装は子 #2830 になった。

前任の担当（#2741の自己作業、終了済み）が branch `codex/parent-2741-issue-2741-primary` で PR #2826 を作った。担当ごとに専用branchが要るため、このworktreeのbranchは前任の検証済みHEAD `f20ea82f91428f436113c268da864351138da5f7` から作ってある。コードはこのHEADから変えない。

## やること

1. #2830 の本文（目的・範囲・Acceptance checklist）を読み、PR #2826 の差分・本文が対応していることを確かめる。
2. このbranchをpushし、PR #2826 と同じ内容のready PRを作る。本文はPR #2826 の本文を使い、冒頭の `Refs #2741` を `Closes #2830`（親 #2741）に変え、「PR #2826 を担当移行のため置き換える」旨を1行加える。PR #2826 は親が閉じるので操作しない。
3. mainとの競合の有無を確認する。競合があればこのbranchでmainを取り込んで解消し、関連テストとpre-commitを通してpushする。競合がなければ追加のcommitはしない。

## 受け渡し

PR番号・完全なHEAD・確認結果を報告し、PR CI完了前に `state: "done"` を返す。正式レビューは親が依頼する。
