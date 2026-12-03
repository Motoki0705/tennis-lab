---
title: body_placementのartifact IDはsolverの計時値を含み、同じ入力でも実行ごとに変わる
summary: S1身体配置の成果物の診断に solver の wall_seconds が入り、artifact IDが実行ごとに変わる。下流の scene_assembly・event_detection のIDとexecution keyにも伝わる。成果物のバイト一致を比べるときは、この計時値を正規化するか、配列単位で比べる。
applies_to: all
source: '#3226 の子 #3301（PR #3325）。clip_037の変更前後の比較で3ノードのIDだけが違い、変更前の同一HEADのCPU再生2回でも再現した（local job 20261203T010238Z_8902bb4981d0_i3301-baseline-placement-repeat）。#3302 の再生でも、配置の計時を含む診断metadataに差があった'
created: &id001 2026-12-03
last_verified: *id001
evidence: 同じ保存済み入力から body_placement を2回再生し、artifact IDと solver.work.wall_seconds・solver.attempts[].final_solve.wall_seconds を比べる
citations:
- path: src/tennis_scene/motion_alignment/temporal_solver.py
  symbol: wall_seconds
---

`body_placement` の成果物には、`solver.work.wall_seconds` と `solver.attempts[].final_solve.wall_seconds` が含まれる。どちらも実行時間なので、同じ入力・同じコードでも値が変わり、artifact IDが毎回変わる。execution keyは同じだが、これを参照する `scene_assembly` と `event_detection` のartifact IDとexecution keyに差が伝わる。

- 高速化・並行化などで「成果物のバイト一致」を確かめるときは、この計時値を正規化してから比べるか、配列とscene NPZ本体で比べる。正規化したフィールドは記録に残す。
- 正規化すると、#3301 の比較では全39ノードとscene metadataが一致した。
