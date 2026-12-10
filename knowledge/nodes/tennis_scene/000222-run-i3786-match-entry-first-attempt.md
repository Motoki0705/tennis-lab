---
id: run-i3786-match-entry-first-attempt
type: run
task: tennis_scene
sequence: 222
recorded_at: '2026-12-08'
title: 試合入口の初回実行と共有コート候補収集の停止
issue: 3786
provider: codex
date: '2026-12-08'
status: failed
summary_impact: none
config:
  match_id: match_001
  clips: [clip_000, clip_001]
  cameras: 4
  fps: 59.94005994005994
metrics:
  exit_code: 1
  media_exports: 2
  codex_turns: 0
  match_inputs_seconds: 661.656
  court_seeds_seconds: 69.456
repro:
  commit: 47ea97534d2ac099f174eb6cc90a7a1951aa604e
  command: .venv/bin/python -m src.tennis_scene.match_pipeline data/tennis_multiview/matches/match_001 --output outputs/issue-3786/real/match_001 --players-per-side 2 --export-fps 59.94005994005994 --external-assets "$assets_root" --clip clip_000 --clip clip_001
artifacts:
  run_dir: knowledge/runs/run-i3786-match-entry-first-attempt
parents:
- run-i3784-match-scene-store
---

元映像と人の作業を入力とする試合入口を共有training queueで実行した。別出力への入力複製と4視点2クリップの切り出しは完了した。共有コートの候補収集で `CourtRegionUnavailable` が発生し、終了値は1だった。Codex呼び出しは0回だった。[コマンドと段ごとの観測](../../runs/run-i3786-match-entry-first-attempt/README.md)

停止したカメラでは、モデルが行列を推定した候補のうち最も多かった支持点は7点で、単独検出の閾値は8点だった。試合入口が選択済みの行列だけを要求していたため、同じ候補を共有コートのRGB評価に渡せなかった。共有コート準備には、各cropの採否と行列、元動画とRGBの来歴が必要である。白線の支持を求める標準条件は3クリップ以上であり、再試行には3本選ぶ。

入口と推定器の受け渡しで停止したため、採用済みコートのモデル、品質判定と研究サマリーの判断を引き継ぐ。学習やTensorBoard計測は対象外とした。
