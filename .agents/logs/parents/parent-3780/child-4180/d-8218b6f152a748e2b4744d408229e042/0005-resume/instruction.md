# 親からの続行指示（#4180）

人間がブラウザのレビュー画面で試行し、保存しました。結果は次のとおりで、受入の証拠として PR #4198 に記録してください。

- 実行: このworktreeで `match-build run outputs/issue-4180/windows-review/match_001 --output outputs/issue-4180/windows-review/statistics --database cleanup --strict`（終了値0）。
- 人間の保存: `match_001/human_annotation/point_outcome_review.json`（18:46:07 書き込み）。3クリップとも `human_reviewed`、変更なし。保存後にレビュー画面は閉じ、同じコマンドが続行した。
- 保存から統計完了まで約5分。段の所要は ingest-audit 9.1秒、upgrade 5.3、schema 4.8、ingest 5.3、hitter 9.1、geometry 5.6、identity 4.9、outcome-gt 5.8、positioning 5.5、statistics 17.3秒。保存から最初の段（upgrade）開始までの約4分の内訳は親が未確認なので、必要ならあなたが確かめて記録する。
- 統計は `status=complete`、3,240セル（complete 297 / partial 467 / unavailable 2,476）、推定の種類も `gt_sha256 30ba7534…` も既存のレビュー済み実行（#4033 の `continuous-3clips-direct-21e2b5a8b6`）と一致。専用DBは `removed`。

## このターンでやること

1. origin/main を #4198 のブランチに取り込み、競合を解消する。main には #4126 と #4127（knowledge の 000231–000232）が入っている。#4198 の knowledge ノードは、取り込み後の main の `.sequence` の次の番号に付け直す。未マージの #4193 が 000233–000235 を使っているので、それとも重ならない番号にする。
2. 上の試行結果を PR 本文と knowledge の記録に反映する。選手名・ペア名・ホームディレクトリの絶対パスは書かない。
3. 取り込み後の HEAD で関連テストと pre-commit を通し、ready にして報告する。範囲は広げない。
