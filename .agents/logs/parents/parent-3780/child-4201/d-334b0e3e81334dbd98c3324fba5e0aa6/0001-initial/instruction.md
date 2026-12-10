# 親からの追加の文脈（#4201）

## 基準

- 調査だけの委任。作業用の worktree は `origin/codex/parent-3780-issue-4033-primary`（PR #4126。試合の生成から統計までをつなぐ入口。main を取り込み済み）を基準に作ってある。コードは変えない。

## 使える材料（読み取り専用）

- 生成した試合と統計: `.claude/worktrees/parent-3780-issue-4033-primary/outputs/issue-4033/continuous-3clips-direct-21e2b5a8b6`。`reconstruction/match_001`（公開済みの試合、3クリップ）、`statistics/`（人のレビューあり、`reviewed_sequence`、3,240件、`reviewed-resume/` に再実行の証拠）、`statistics-annotated-reference/`（AI の推定だけの参照。3,132セル = complete 95 / partial 228 / unavailable 2,809）。ほかのワーカーが使っているので書き換えない。
- 既存の試合: `data/tennis_multiview/matches/match_001`（69クリップ、全フレームにボール位置がある旧来の注釈）。既存の手順で作った統計は 3,412 セル。
- 分析だけの経路: `python -m src.tennis_scene.analytics match-build run <試合> --output <出力先> --database cleanup [--mode annotated_sequence] --strict`。専用の PostgreSQL コンテナを作って片付ける。GPU は使わない。依存の入った `PYTHONPATH` は `../parent-3780-issue-4033-primary/outputs/issue-4033/pydeps` が使える。
- 注釈の定義: `src/tennis_scene/match_pipeline/ai_annotation_schema.md`。
- 既に分かっている数値: ボール3Dの元になった位置のフレーム数は、既存 356 / 561 / 1,516 に対して生成 263 / 541 / 972。`clip_002` の `no_active_ball` は 544 フレーム。

## 進め方

- まず (a) の一覧をコードから作り、次に (b) の突き合わせ、(c)、(d)、(e) の順に進める。
- 対照を揃えるための新しい出力は、この worktree の `outputs/issue-4201/` に置く。
- 並行して、ボールの観測源を Codex の注釈1つにする変更（#4181、PR #4193）が進んでいる。ニューラルネットのボール検出が試合パイプラインから無くなるので、アクティブでない区間には、どの段にもボールの観測が無い状態になる。調査はこの前提で行う。

## 報告

- Issue コメントに (a)〜(e) を書き、最終報告には要点と、人間が決める点を短くまとめる。
- 人間は所要時間を気にしている。網羅より、判定に効く分岐と、3クリップで実際に差が出たセルを優先する。
- 公開リポジトリなので、選手名・ペア名（`match.json` の `sides` の値を含む）・メールアドレス・ホームディレクトリの絶対パスを書かない。パスは repo からの相対で書く。確認していないことは未確認と書く。
