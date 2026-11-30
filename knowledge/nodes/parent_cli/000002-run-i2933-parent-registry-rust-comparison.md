---
id: run-i2933-parent-registry-rust-comparison
type: run
task: parent_cli
sequence: 2
recorded_at: '2026-11-30'
title: 親registryのRust化とファイル単位の再検証の比較
issue: 2933
provider: codex
date: '2026-11-30'
status: done
summary_impact: none
config:
  baseline_revision: b3356377e51d4e7e9d9de19480bbb19f6592f286
  candidate_revision: 5045137437889a52b68cbe2cda3975b9bfb7e140
  driver: tests/benchmarks/agents_ops/parent_profile.py
  driver_revision: 5045137437889a52b68cbe2cda3975b9bfb7e140
  driver_sha256: 1b0374a5a8dc652fdcb568b2737aa4dae33bbaa02cafdd4a0b83bd64fd138f8a
  state_records: 68
  baseline_state_bytes: 28192223
  candidate_state_bytes: 28192233
  commands: [status, register, delegate, review-request, wait-worker, merge-status]
  conditions: ['5:50:warm:3', '1:50:warm:3', '10:50:warm:1']
  status_followup_condition: '5:50:warm:6'
  status_followup_order: [baseline, candidate, candidate, baseline]
  python: 3.11.15
  cpus: 12
  wall_clock: Popen to wait4
  cpu_clock: wait4 user+system
metrics:
  processes_per_revision: 168
  errors: 0
  c5_l50_cpu_p95_seconds:
    baseline: {status: 0.694, register: 5.643, delegate: 12.592, review-request: 13.333, wait-worker: 0.772, merge-status: 0.677}
    candidate: {status: 0.655, register: 1.110, delegate: 1.177, review-request: 1.070, wait-worker: 0.338, merge-status: 0.337}
  c5_l50_wall_p95_seconds:
    baseline: {status: 1.677, register: 29.545, delegate: 60.112, review-request: 62.896, wait-worker: 1.006, merge-status: 0.736}
    candidate: {status: 1.725, register: 7.068, delegate: 6.300, review-request: 4.862, wait-worker: 0.857, merge-status: 0.356}
  c5_l50_registry_cpu_seconds_at_p95:
    baseline: {status: 0.268733, register: 4.770525, delegate: 11.590726, review-request: 12.191815, wait-worker: 0.433081, merge-status: 0.335373}
    candidate: {status: 0.114189, register: 0.156104, delegate: 0.204108, review-request: 0.196599, wait-worker: 0.014700, merge-status: 0.007258}
  c5_l50_registry_cpu_reduction_percent:
    register: 96.7
    delegate: 98.2
    review-request: 98.4
  c5_l50_status_followup:
    processes_per_revision: 60
    errors: 0
    baseline: {cpu_p95_seconds: 0.837, wall_p95_seconds: 1.847}
    candidate: {cpu_p95_seconds: 0.714, wall_p95_seconds: 1.774}
  full_registry_parse_python_seconds: 0.058590
  full_registry_parse_rust_seconds: 0.045148
artifacts:
  run_dir: knowledge/runs/run-i2933-parent-registry-rust-comparison
  rows_baseline: knowledge/runs/run-i2933-parent-registry-rust-comparison/rows-baseline.jsonl
  rows_candidate: knowledge/runs/run-i2933-parent-registry-rust-comparison/rows-candidate.jsonl
  summary_baseline: knowledge/runs/run-i2933-parent-registry-rust-comparison/summary-baseline.json
  summary_candidate: knowledge/runs/run-i2933-parent-registry-rust-comparison/summary-candidate.json
  status_followup_rows: knowledge/runs/run-i2933-parent-registry-rust-comparison/status-abba-rows.jsonl
  status_followup_summary: knowledge/runs/run-i2933-parent-registry-rust-comparison/status-abba-summary.json
  host: knowledge/runs/run-i2933-parent-registry-rust-comparison/host.json
  environment: knowledge/runs/run-i2933-parent-registry-rust-comparison/environment.json
  primitives_rust: knowledge/runs/run-i2933-parent-registry-rust-comparison/primitives-rust.json
  repro: knowledge/runs/run-i2933-parent-registry-rust-comparison/repro.sh
parents: []
relations:
- rel: compares
  to: run-i2931-parent-cli-profile-baseline
papers: []
tags:
- profiling
- rust
---

## 計測条件

親 registry の読取・再検証・保存を Rust へ移した [#2933](https://github.com/Motoki0705/tennis-lab/issues/2933) の候補を比較した。C1 を取り込んだ main `b3356377e` と、[実装 PR #2951](https://github.com/Motoki0705/tennis-lab/pull/2951) の `504513743` を同じドライバーで実行した。2026-11-30 12:11:40–12:29:48 JST に baseline、12:29:48–12:33:47 JST に候補を測った。同じローカルジョブと共有 `.venv` を使い、前後で Python と全パッケージの版が一致した。

[C1 の計測](000001-run-i2931-parent-cli-profile-baseline.md)と同じ6コマンド、GitHub 応答遅延50 ms、warm cache を使った。c1 は各3プロセス、c5 は各15プロセス、c10 は各10プロセスで、各版168プロセスを実行し、想定外終了は0件だった。合成 v2 state は両版とも68件で、最大レコードは9,944,642バイト。総容量は28,192,223バイトと28,192,233バイトだった。各 batch の開始前に seed を復元した。

壁時計は起動から `wait4` まで、CPU は `wait4` の user と system の合計で、子プロセスを含む。CPU p95 は線形補間し、部品別 CPU は CPU の p95 順位に最も近いプロセスの内訳を示す。registry の内訳には Python 側の区間と Rust 子プロセスの CPU を含めた。GitHub と systemd は計測用の実装を使い、flock は実際に取得した。

## c5 の結果

値の単位は秒。各セルは baseline → 候補。

| コマンド | CPU p95 | registry CPU | 壁時計 p95 | lock 待ち p95 |
|---|---:|---:|---:|---:|
| register | 5.64 → 1.11 | 4.77 → 0.16 | 29.54 → 7.07 | 23.04 → 5.21 |
| delegate | 12.59 → 1.18 | 11.59 → 0.20 | 60.11 → 6.30 | 44.53 → 1.81 |
| review-request | 13.33 → 1.07 | 12.19 → 0.20 | 62.90 → 4.86 | 47.06 → 1.30 |
| status | 0.69 → 0.65 | 0.27 → 0.11 | 1.68 → 1.73 | 0.00 → 0.00 |
| wait-worker | 0.77 → 0.34 | 0.43 → 0.01 | 1.01 → 0.86 | 0.00 → 0.00 |
| merge-status | 0.68 → 0.34 | 0.34 → 0.01 | 0.74 → 0.36 | 0.00 → 0.00 |

書込み3コマンドは CPU p95 の目標（1.2、1.5、1.2秒）を満たした。registry CPU は順に96.7%、98.2%、98.4%減り、90%削減の目標を満たした。`delegate` では registry の読込回数 p50 が123回から5回、読込量 p50 が3.47 GBから28.26 MB、排他 registry lock 保持の p95 が11.97秒から0.70秒へ縮んだ。c1 と c10 でも書込み3コマンドの CPU と壁時計の p95 が短くなった。

読み取り系では3コマンドとも CPU p95 が短くなった。最初の c5 の `status` は壁時計 p95 が0.048秒増えた。GitHub 要求数の中央値は両版とも19件、lock 待ちは0秒だった。全条件の計測では baseline 開始、候補開始、候補終了の CPU PSI（`some avg10`）がそれぞれ0.00、16.60、7.86%、1分 load average が1.49、10.26、11.78だった。c5 `status` の各 batch の開始時だけでも CPU PSI は baseline 0.57–0.86%、候補4.55–6.02%だった。c1 と c10 の `status` の壁時計 p95 は1.81→1.59秒、2.49→1.91秒だった。

## c5 の `status` の追試

2026-11-30 12:39:35–12:45:20 JST に、同じ2版・ドライバー・`.venv` で実行順を入れ替えた。候補の Rust バイナリも初回と同一。4ブロックを baseline、候補、候補、baseline の順で実行し、各ブロックは同じ c5・50 ms・warm の6バッチ（30プロセス）。合成 state の規模は各ブロックで68件、約28.19 MB。想定外終了は0件。各バッチ開始時の CPU PSI は baseline 1.04–2.54%、候補1.54–2.53%だった。

| 集計 | 版ごとのプロセス数 | CPU p95 (秒) | 壁時計 p95 (秒) |
|---|---:|---:|---:|
| baseline → 候補の順 | 30 | 0.848 → 0.740 | 1.859 → 1.789 |
| 候補 → baseline の順 | 30 | 0.817 → 0.633 | 1.828 → 1.641 |
| 版別に全件を集計 | 60 | 0.837 → 0.714 | 1.847 → 1.774 |

両順序で CPU と壁時計の p95 が短縮した。候補の registry CPU は0.319→0.129秒、registry 読込量の中央値は56.40→28.21 MBだった。GitHub 要求数の中央値は19件、lock 待ちは0秒だった。最初の比較の壁時計増加と、負荷範囲が重なる追試での短縮をそれぞれ記録した。

## 全件処理とプロセス間通信の費用

候補版が生成した同じ68ファイルで、Python の標準 `json`（重複キー検査付き）と製品の Rust パーサーを比較した。各基本操作の CPU 時間は5回中の最小値。Python は検査済み UTF-8 文字列を parse し、Rust はバイト列から直接 parse する。

| 基本操作 | Python (ms) | Rust (ms) |
|---|---:|---:|
| 全件読込 | 3.01 | 3.74 |
| 全件 UTF-8 処理 | 19.98 | 16.39 |
| 全件 parse・重複キー検査 | 58.59 | 45.15 |
| 全件複製 | 35.08 | 8.07 |
| 全件同値比較 | 2.87 | 4.24 |
| 最大1件の永続形式への serialize | 20.65 | 6.43 |

同じ全件を parse した場合の短縮は約23%だった。書込みコマンドの registry CPU が約97–98%減った主な要因は、読込回数・量の実測から、ファイル指紋の導入で繰り返す全件読込がなくなったことだと考えられる。

子プロセスの起動から空の `load`、終了までの壁時計 p50 は1.88 msだった。再利用中の `get` 往復は、parse 済みの1,847バイトの応答で0.20 ms、9,910,776バイトで37.73 ms。15回の中央値で、Python の JSON 復号も含む。view や transaction 内で子を再利用し、必要な記録に限って転送する設計は、特に大きい応答の転送費用を抑える。

## 検証と適用条件

実装 PR の agents_ops 全体試験は13,346 passed、4 skipped、終了値0（`df02bb30d98432a62a7d366e3dfa77f652bd5c99`）。4件は Playwright を要するローカルのブラウザー試験。実装・試験・依存 lock が同一の計測版でも、94件の関係試験と [PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46345459544) が成功した。

この記録は合成 state での候補の検証であり、運用の入口を世代へ切り替える [C5 の PR](https://github.com/Motoki0705/tennis-lab/pull/2950) が適用の前提になる。運用への採用判断はこの計測では更新していない。
