---
id: run-i2933-registry-after-runtime-cutover
type: run
task: parent_cli
sequence: 3
recorded_at: '2026-11-30'
title: C5 統合後の親 registry 書込み性能
issue: 2933
provider: codex
date: '2026-11-30'
status: done
summary_impact: none
config:
  baseline_revision: f4fe92dca0b6f77cccde0358a8b45d2a9e34177a
  candidate_revision: 72e0e6a51371c74237679cd3a86aa76cb7551641
  driver: tests/benchmarks/agents_ops/parent_profile.py
  driver_revision: 72e0e6a51371c74237679cd3a86aa76cb7551641
  driver_sha256: 05aadfcf493e89ff7eadb45d3594e2fd2b1dca8caca30e72b98096b6eab99a53
  native_sha256: 9b9f7c9896e7201a7b16fb55fc064733b201591cc4465c2683d1ccaa9aacfa5c
  conditions: ['5:50:warm:3']
  register_followup: {condition: '5:50:warm:6', cpu_profile_processes: 5}
  commands: [register, delegate, review-request]
  state_records: 68
  baseline_state_bytes: 28192213
  candidate_state_bytes: 28192223
  python: 3.11.15
metrics:
  processes_per_revision: 45
  errors: 0
  c5_l50_cpu_p95_seconds:
    baseline: {register: 6.593, delegate: 17.238, review-request: 14.398}
    candidate: {register: 1.229, delegate: 1.291, review-request: 1.126}
  c5_l50_registry_cpu_reduction_percent: {register: 96.87, delegate: 98.52, review-request: 98.23}
  c5_l50_cpu_targets_met: {register: false, delegate: true, review-request: true}
  register_followup:
    cpu_p95_seconds: 1.196033
    combined_cpu_p95_seconds: 1.220350
    processes: 30
    combined_processes: 45
    profile_catalog_validations: 111
    profile_one_edit_apart_calls: 2208900
artifacts:
  run_dir: knowledge/runs/run-i2933-registry-after-runtime-cutover
  rows_baseline: knowledge/runs/run-i2933-registry-after-runtime-cutover/rows-baseline.jsonl
  rows_candidate: knowledge/runs/run-i2933-registry-after-runtime-cutover/rows-candidate.jsonl
  summary_baseline: knowledge/runs/run-i2933-registry-after-runtime-cutover/summary-baseline.json
  summary_candidate: knowledge/runs/run-i2933-registry-after-runtime-cutover/summary-candidate.json
  comparison: knowledge/runs/run-i2933-registry-after-runtime-cutover/comparison.json
  register_followup_rows: knowledge/runs/run-i2933-registry-after-runtime-cutover/followup-rows.jsonl
  register_followup_summary: knowledge/runs/run-i2933-registry-after-runtime-cutover/followup-summary.json
  environment: knowledge/runs/run-i2933-registry-after-runtime-cutover/environment.json
  host: knowledge/runs/run-i2933-registry-after-runtime-cutover/host.json
  generation: knowledge/runs/run-i2933-registry-after-runtime-cutover/generation.json
  repro: knowledge/runs/run-i2933-registry-after-runtime-cutover/repro.sh
parents: []
relations:
- rel: compares
  to: run-i2933-parent-registry-rust-comparison
papers: []
tags:
- profiling
- rust
---

## C5 統合後の対比較

C5 の main マージ `f4fe92dca` と、C5 を取り込んだ Rust 候補 `72e0e6a51` を同じ `.venv` と C5 対応ドライバーで続けて実行した。2026-11-30 16:00:46–16:10:44 JST に baseline、16:10:44–16:13:05 JST に候補を測った。Python と全パッケージの版は計測前後で一致した。

c5・遅延50 ms・warm、各コマンド3バッチ・15プロセス。合成 v2 state は68件、各版約28.19 MBで、最大記録は9,944,642バイト。両版とも想定外終了は0件だった。C5 の開発起動環境で CLI を実行し、GitHub と systemd は計測用の実装を使った。flock は実際に取得した。CPU は `wait4` の user＋system（子プロセスを含む）。registry CPU は CPU p95 順位に最も近いプロセスの内訳で、Rust 子の CPU を含む。

| コマンド | CPU p95（秒） | registry CPU（秒） | 削減率 | 壁時計 p95（秒） | lock 待ち p95（秒） |
|---|---:|---:|---:|---:|---:|
| register | 6.593 → 1.229 | 5.586 → 0.175 | 96.87% | 33.351 → 7.508 | 25.968 → 5.516 |
| delegate | 17.238 → 1.291 | 15.744 → 0.233 | 98.52% | 81.540 → 6.205 | 61.219 → 1.786 |
| review-request | 14.398 → 1.126 | 13.188 → 0.233 | 98.23% | 68.011 → 4.798 | 51.241 → 1.209 |

registry CPU は3コマンドで90%以上減った。`delegate` と `review-request` の CPU p95 は目標内で、`register` は1.2秒を約29 ms超えた。`register` の最も CPU 時間が長い3プロセスは各バッチに1件あり、1.217–1.247秒、いずれも GitHub 要求は34回だった。対応する前回の CPU p95 順位では、`register` 全体1.102秒、registry 0.156秒、import 0.173秒、未分類0.610秒。本回では全体1.221秒、registry 0.175秒、import 0.204秒、未分類0.666秒と複数区間が増えた。候補の Rust バイナリは前回と同じだった。初回の詳細は[切替前の比較](000002-run-i2933-parent-registry-rust-comparison.md)に残した。

baseline 開始、候補開始、候補終了の CPU PSI `some avg10` は2.39%、6.75%、1.75%。1分 load average は6.80、9.05、7.86だった。切替前と実行時刻・ドライバー・ロック構成が異なるため、切替前後の差から各要因の寄与は算出できない。運用への採用判断はこの記録では更新していない。

## `register` の追試と CPU 内訳

2026-11-30 17:02:59–17:05:44 JST に、同じ候補 HEAD・ドライバー・`.venv`・Rust バイナリで c5・50 ms・warm の6バッチを追加した。合成 v2 state は68件、28,192,363バイト。通常計測30プロセスと `cProfile` を使用した5プロセスが想定どおり終了した。CPU PSI `some avg10` は開始5.02%、終了6.46%だった。

通常計測30件の CPU p95 は1.196秒、壁時計 p95 は7.451秒、lock 待ち p95 は5.478秒だった。初回の15件を合わせた45件では CPU p95 が1.220秒、壁時計 p95 が7.488秒、lock 待ち p95 が5.496秒だった。

プロファイルした5件では掲示板が計測 CPU の72.9%を占め、`validate_names` が111回、`one_edit_apart` が220万8,900回呼ばれた。200件の同じ名前集合を割当・照合のたびに検査し、毎回19,900組の編集距離を比較していた。プロファイルの比率は計測オーバーヘッドを含むため、ボトルネックの特定に用いた。登録経路の次の変更では、1文字を除いた綴りと位置の照合で同じ拒否条件を実装する。

## 一時世代の検証

同じ候補を一時 bare origin に置き、統合版の `tl-runtime update` で世代 `000001-72e0e6a51371` を有効化した。検査は `passed`。manifest は `preparation: 1` と `tl-registry` の SHA-256 を記録し、ops の bytecode 374ファイルと `.native/bin/tl-registry` を確認した。世代の `tl parent … state-migrate` は v1 の1記録を v2 へ移し、backup と親記録の内容が一致した。隔離世代からバイナリを一時的に外すと終了2・`native_binary_unavailable` になり、保存済みデータは同じだった。

同じ HEAD で契約・profile・世代試験は51件通過（24.33秒）。agents_ops 全 E2E は4,771件通過・4件スキップ（2,427.05秒）。結果は [実装 PR #2951](https://github.com/Motoki0705/tennis-lab/pull/2951) に紐付けた。
