---
id: run-i3786-annotation-runtime-boundary
type: run
task: tennis_scene
sequence: 227
recorded_at: '2026-12-09'
title: ボール2D登録検査での実行ルート境界
issue: 3786
provider: codex
date: '2026-12-09'
status: failed
summary_impact: none
config:
  device: cpu
  match_id: match_001
  clips: [clip_000, clip_001, clip_033]
metrics:
  checked_stage_artifacts: 1606
  exit_code: 1
  elapsed_seconds: 227.691
  codex_turns: 0
repro:
  commit: a9ebc43b9a6f85d40c18983cac1a9c6b69864847
  command: timeout --kill-after=15s 1800s .venv/bin/python knowledge/runs/run-i3786-annotation-runtime-boundary/check_registration.py
artifacts:
  run_dir: knowledge/runs/run-i3786-annotation-runtime-boundary
parents:
- run-i3786-match-entry-before-ball-registration
---

元動画からの再構成で完了した成果物1,606件は進捗台帳のチェックサムと一致した。フレーム列の型検証は通った。明示した保管ディスク上の注釈実行ルートで要求ファイルへの参照を作るとき、ソースリポジトリを境界に使う検証が拒否した。終了値は1で、Codexの呼び出しは0回だった。[観測と停止理由](../../runs/run-i3786-annotation-runtime-boundary/README.md)

停止は要求ファイルのパス生成であり、モデルや採用条件の評価には進まなかった。研究サマリーの判断を引き継ぐ。学習とTensorBoard計測は対象外だった。
