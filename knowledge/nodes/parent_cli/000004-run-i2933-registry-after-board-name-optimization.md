---
id: run-i2933-registry-after-board-name-optimization
type: run
task: parent_cli
sequence: 4
recorded_at: '2026-11-30'
title: 名前検査改善後の親 registry 書込み性能
issue: 2933
provider: codex
date: '2026-11-30'
status: done
summary_impact: none
config:
  baseline_revision: f4fe92dca0b6f77cccde0358a8b45d2a9e34177a
  candidate_revision: 74d8a17b2b3d79046774b7af9db11d4a576e96ac
  driver: tests/benchmarks/agents_ops/parent_profile.py
  driver_revision: 74d8a17b2b3d79046774b7af9db11d4a576e96ac
  driver_sha256: 05aadfcf493e89ff7eadb45d3594e2fd2b1dca8caca30e72b98096b6eab99a53
  native_sha256: 9b9f7c9896e7201a7b16fb55fc064733b201591cc4465c2683d1ccaa9aacfa5c
  conditions: ['5:50:warm:3']
  commands: [register, delegate, review-request]
  state_records: 68
  baseline_state_bytes: 28192203
  candidate_state_bytes: 28192213
  python: 3.11.15
metrics:
  processes_per_revision: 45
  errors: 0
  c5_l50_cpu_p95_seconds:
    baseline: {register: 6.844, delegate: 15.698, review-request: 12.548}
    candidate: {register: 0.874, delegate: 1.175, review-request: 0.998}
  c5_l50_registry_cpu_reduction_percent: {register: 97.05, delegate: 98.48, review-request: 98.18}
  c5_l50_cpu_targets_met: {register: true, delegate: true, review-request: true}
  name_catalog_cpu_p50_ms: {previous: 14.302, candidate: 0.506}
artifacts:
  run_dir: knowledge/runs/run-i2933-registry-after-board-name-optimization
  rows_baseline: knowledge/runs/run-i2933-registry-after-board-name-optimization/rows-baseline.jsonl
  rows_candidate: knowledge/runs/run-i2933-registry-after-board-name-optimization/rows-candidate.jsonl
  summary_baseline: knowledge/runs/run-i2933-registry-after-board-name-optimization/summary-baseline.json
  summary_candidate: knowledge/runs/run-i2933-registry-after-board-name-optimization/summary-candidate.json
  comparison: knowledge/runs/run-i2933-registry-after-board-name-optimization/comparison.json
  environment: knowledge/runs/run-i2933-registry-after-board-name-optimization/environment.json
  host: knowledge/runs/run-i2933-registry-after-board-name-optimization/host.json
  generation: knowledge/runs/run-i2933-registry-after-board-name-optimization/generation.json
  repro: knowledge/runs/run-i2933-registry-after-board-name-optimization/repro.sh
parents: []
relations:
- rel: compares
  to: run-i2933-registry-after-runtime-cutover
papers: []
tags:
- profiling
- rust
---

## 名前検査の改善

前回の C5 統合版では `register` の CPU p95 が1.229秒で、追試と合わせた45件でも1.220秒だった。名前検査が目立ったため、全ペアの比較を、1文字を除いた綴りと位置の照合に置き換えた。1文字の挿入・削除・置換を拒否する条件と一覧の順序を保った。前回の値とプロファイル内訳は [C5 統合後の対比較](000003-run-i2933-registry-after-runtime-cutover.md) にある。

1–4文字の異なる ASCII 名の7,140組で、旧版の採否およびエラーと一致した。実際の200名一覧を同じプロセスで旧実装と新実装を交互に各30回検査したときの CPU 時間中央値は14.302→0.506 msだった。本計測の Rust バイナリは前回と同一。

## 対比較

C5 の main マージ `f4fe92dca` と名前検査修正後の実装 `74d8a17b2` を、同じ `.venv` とドライバーで実行した。2026-11-30 17:14:24–17:23:53 JST に baseline、17:23:53–17:25:59 JST に候補を測った。Python と全パッケージの版は計測前後および前回の対比較と一致した。

c5・遅延50 ms・warm、各コマンド3バッチ・15プロセス。両版とも想定外終了は0件だった。合成 v2 state は各版とも68件・約28.19 MB、最大記録は9,944,642バイト。C5 の開発起動環境で CLI を実行した。GitHub と systemd は計測用の実装を使い、flock は実際に取得した。CPU は `wait4` の user＋system（子プロセスを含む）。registry CPU は CPU p95 順位に最も近いプロセスの内訳で、Rust 子の CPU を含む。

| コマンド | CPU p95（秒） | registry CPU（秒） | 削減率 | 壁時計 p95（秒） | lock 待ち p95（秒） |
|---|---:|---:|---:|---:|---:|
| register | 6.844 → 0.874 | 5.798 → 0.171 | 97.05% | 34.600 → 6.918 | 27.011 → 5.157 |
| delegate | 15.698 → 1.175 | 14.439 → 0.219 | 98.48% | 75.321 → 6.079 | 56.526 → 1.787 |
| review-request | 12.548 → 0.998 | 11.494 → 0.209 | 98.18% | 59.230 → 4.613 | 44.245 → 1.183 |

3コマンドとも CPU p95 と registry CPU の目標を満たした。試験開始からの CPU PSI `some avg10` は baseline 開始7.57%、候補開始5.50%、候補終了6.75%。1分 load average は7.68、6.70、8.70だった。前回候補の `register` の p95 は1.229秒、本回は0.874秒。別時刻の値の差なので、全体差のうち名前検査だけの寄与は切り出していない。この run は書込み3コマンドを対象とし、運用への採用判断は更新していない。

## 同じ HEAD の検証

一時 bare origin と runtime で世代 `000001-74d8a17b2b3d` が `passed` になった。`preparation: 1`、ops の bytecode 374ファイルと `.native/bin/tl-registry` のハッシュを確認した。世代の `tl parent … state-migrate` が v1 の1件を v2 へ移行し、バイナリ欠落時は終了2・`native_binary_unavailable` が返った。欠落時の永続データは同一だった。

契約・profile・世代試験は51件成功（22.15秒）。agents_ops 全 E2E は4,773件成功、Playwright 未導入の4件スキップ（1,918.38秒）。[実装 PR #2951](https://github.com/Motoki0705/tennis-lab/pull/2951)
