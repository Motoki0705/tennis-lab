---
id: run-i2933-registry-review-final
type: run
task: parent_cli
sequence: 5
recorded_at: '2026-11-30'
title: レビュー修正後の親 registry の読取り・書込み性能
issue: 2933
provider: codex
date: '2026-11-30'
status: done
config:
  baseline_revision: f4fe92dca0b6f77cccde0358a8b45d2a9e34177a
  candidate_revision: e3213821d856a14bf0eeda975fbc44fe460d31ff
  driver: tests/benchmarks/agents_ops/parent_profile.py
  driver_revision: e3213821d856a14bf0eeda975fbc44fe460d31ff
  driver_sha256: 05aadfcf493e89ff7eadb45d3594e2fd2b1dca8caca30e72b98096b6eab99a53
  native_sha256: a00b91a85cc0fa2f516533df593657e828f53d1867fdf216500a8a8bc0fd009c
  conditions:
  - 5:50:warm:3
  commands:
  - status
  - wait-worker
  - merge-status
  - register
  - delegate
  - review-request
  python: 3.11.15
  environment_sha256: 028ed00cf8972901eea77774124f2159fd605ad1a4900e406961e72ed9e1d6c6
  state_records: 68
  baseline_state_bytes: 28192403
  candidate_state_bytes: 28192413
metrics:
  processes_per_revision: 90
  errors: 0
  c5_l50_cpu_p95_seconds:
    baseline:
      status: 0.992
      wait-worker: 0.861
      merge-status: 0.745
      register: 8.388
      delegate: 19.059
      review-request: 15.139
    candidate:
      status: 0.715
      wait-worker: 0.357
      merge-status: 0.381
      register: 0.982
      delegate: 1.315
      review-request: 1.159
  c5_l50_wall_p95_seconds:
    baseline:
      status: 2.234
      wait-worker: 1.205
      merge-status: 1.004
      register: 47.644
      delegate: 106.684
      review-request: 84.46
    candidate:
      status: 2.183
      wait-worker: 1.018
      merge-status: 0.535
      register: 8.338
      delegate: 7.934
      review-request: 6.305
  c5_l50_registry_cpu_reduction_percent:
    status: 66.47
    wait-worker: 95.82
    merge-status: 97.09
    register: 97.56
    delegate: 98.67
    review-request: 98.38
artifacts:
  run_dir: knowledge/runs/run-i2933-registry-review-final
  rows_baseline: knowledge/runs/run-i2933-registry-review-final/rows-baseline.jsonl
  rows_candidate: knowledge/runs/run-i2933-registry-review-final/rows-candidate.jsonl
  summary_baseline: knowledge/runs/run-i2933-registry-review-final/summary-baseline.json
  summary_candidate: knowledge/runs/run-i2933-registry-review-final/summary-candidate.json
  comparison: knowledge/runs/run-i2933-registry-review-final/comparison.json
  environment: knowledge/runs/run-i2933-registry-review-final/environment.json
  host: knowledge/runs/run-i2933-registry-review-final/host.json
  generation: knowledge/runs/run-i2933-registry-review-final/generation.json
  repro: knowledge/runs/run-i2933-registry-review-final/repro.sh
parents: []
relations:
- rel: compares
  to: run-i2933-registry-after-board-name-optimization
papers: []
tags:
- profiling
- rust
summary_impact: none
---

## 比較条件

C5 の main マージ `f4fe92dca` と、レビュー指摘対応後の実装 `e3213821d` を同じドライバーと .venv で比べた。2026-11-30 21:52:36–22:08:36 JST に baseline、22:08:36–22:12:00 JST に候補を測った。ローカルジョブ内で順に計測し、pytest は計測の後に開始した。再現手順に使ったドライバーと実装は、上の完全 SHA で固定した。

c5・遅延50 ms・warm、各コマンド各版3バッチ・15プロセス。合成 v2 registry は68件・約28.19 MB、最大の記録は9,944,642バイトだった。GitHub と systemd はテスト用、flock は実際に取得した。CPU は `wait4` の user と system の合計で、子プロセスを含む。registry CPU は CPU p95 順位に最も近いプロセスの内訳で、Rust の子プロセスを含む。表は baseline → 候補。全180プロセスの保存行から集計した。`wait-worker` は待機中の worker を置かずに0.5秒で時間切れにするケースで、両版の全30件が想定どおり終了124。他の150件は終了0だった。[再現手順](../../runs/run-i2933-registry-review-final/repro.sh)

## 結果

| コマンド | CPU p95（秒） | 壁時計 p95（秒） | lock 待ち p95（秒） | registry CPU（秒） | registry CPU 削減率 |
|---|---:|---:|---:|---:|---:|
| status | 0.992 → 0.715 | 2.234 → 2.183 | 0.000 → 0.000 | 0.376 → 0.126 | 66.47% |
| wait-worker | 0.861 → 0.357 | 1.205 → 1.018 | 0.000 → 0.000 | 0.497 → 0.021 | 95.82% |
| merge-status | 0.745 → 0.381 | 1.004 → 0.535 | 0.000 → 0.000 | 0.340 → 0.010 | 97.09% |
| register | 8.388 → 0.982 | 47.644 → 8.338 | 36.745 → 6.082 | 7.463 → 0.182 | 97.56% |
| delegate | 19.059 → 1.315 | 106.684 → 7.934 | 81.116 → 2.704 | 17.557 → 0.234 | 98.67% |
| review-request | 15.139 → 1.159 | 84.460 → 6.305 | 64.154 → 2.100 | 13.868 → 0.224 | 98.38% |

読取り3コマンドはいずれも CPU と壁時計の p95 が短くなった。書込み3コマンドは CPU p95 の上限（`register` 1.2秒、`delegate` 1.5秒、`review-request` 1.2秒）と registry CPU 90%以上削減を満たした。想定外終了は0件だった。共有ホストの CPU PSI の `some avg10` は baseline 開始35.40%、候補開始36.71%、候補終了38.84%。結果は、この負荷の時間帯で観測したものである。[プロセス行と集計](../../runs/run-i2933-registry-review-final/)

## 世代確認

一時の RUNTIME_HOME では、registry の排他ロック中に候補が `held/registry_lock_busy` となり、解除後の通常 `update` で同じ候補が `passed` になった。v1 から v2 への移行とバックアップを確認した。Rust バイナリ欠落時は終了2・`native_binary_unavailable` となり、永続データを保持した。

この計測はレビュー指摘後の性能の受入判定を補う。運用への採用判断は親のレビュー進行で扱う。[実装 PR #2951](https://github.com/Motoki0705/tennis-lab/pull/2951)
