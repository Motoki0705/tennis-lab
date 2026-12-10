# 親からの続行指示（#4182）

(3) と (4) の注釈がそろいました。4種類で12本（3クリップ×4視点）と比較表を作ってください。

## 入力（読み取り専用。書き換えない）

- (1) 旧来: `data/tennis_multiview/matches/match_001`（`clip_000`〜`clip_002`）
- (2) `gpt-6.1-sol`: `.claude/worktrees/parent-3780-issue-4033-primary/outputs/issue-4033/continuous-3clips-direct-21e2b5a8b6/reconstruction/match_001`
- (3) `gpt-6.2-sol`: `.claude/worktrees/parent-3780-issue-4181-primary/outputs/issue-4181/new-route-gpt-6.2-sol/reconstruction/match_001`
- (4) `gpt-6.1-terra`: `.claude/worktrees/parent-3780-issue-4181-primary/outputs/issue-4181/new-route-gpt-6.1-terra/reconstruction/match_001`

モデル名は `gpt-6.1-terra` が正しい綴りです（前回の指示の `tera` は誤り）。(3)(4) とも `ai_annotation/ball_positions/clip_NNN.json` と `ai_annotation/ball_events/clip_NNN.json` が3クリップ分あります。#4181 のワーカー報告では、ボール3Dの有効フレームは (3) 263 / 540 / 972、(4) 263 / 540 / 976 です。数え方が違う場合は理由を報告してください。

## 出力

- 12本の動画と `comparison.json` を `outputs/issue-4182/` の下の新しいディレクトリに置く。1本 12 MiB 以下、H.264・yuv420p・先頭 moov。
- 比較表には、2種類のときと同じ指標を4種類の組（特に (2) 対 (3)、(2) 対 (4)、(3) 対 (4)）について入れる。
- 道具のコードを変えた場合は PR #4195 に push し、テストと pre-commit を通す。変えない場合は push 不要。

## 報告

12本の場所、各本の容量・フレーム数・fps、比較表の要点（フレーム数、画素差の中央値と95パーセンタイル、10画素超の割合、イベント種類と細分類の一致）を報告してください。動画と静止画は Issue・PR・コメントに添付しない。公開リポジトリなので選手名・ペア名・ホームディレクトリの絶対パスを書かない。範囲は広げない。
