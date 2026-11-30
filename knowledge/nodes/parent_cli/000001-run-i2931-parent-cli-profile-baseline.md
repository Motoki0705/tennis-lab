---
id: run-i2931-parent-cli-profile-baseline
type: run
task: parent_cli
sequence: 1
recorded_at: '2026-11-30'
title: 親CLIの部品別CPU時間のBaseline（合成68件・並行1/5/10）
issue: 2931
provider: claude
date: '2026-11-30'
status: done
summary_impact: none
config:
  revision: a5af0599318a481af9ec89f349f51fd13a5bf938
  driver: tests/benchmarks/agents_ops/parent_profile.py
  driver_revision: a5af0599318a481af9ec89f349f51fd13a5bf938
  driver_sha256: 3cd5a5fa27c8f37f1be9b1c899344be3613f374890795bcfe4706995c51e9cee
  main_revision: 6f80e1763f76f01d2e07d49ac281e3d6561f60c7
  before_hook_fix_revision: e3b55f13622c05e28e59fdc3ba0e7e236a507c65
  wall_clock: Popen to wait4
  cpu_clock: wait4 user+system
  state_records: 68
  state_total_bytes: 28192193
  state_max_bytes: 9944642
  commands: [status, register, delegate, review-request, wait-worker, merge-status]
  conditions: ['5:50:warm:3', '5:0:warm:1', '5:200:warm:1', '5:50:cold:1', '1:50:warm:3', '10:50:warm:1']
  no_metrics_repeats: 3
  profile_batch: c5 l50 warm, 5 processes per command and clock (cpu, wall)
  python: 3.11.15
  cpus: 12
  host: WSL2 Linux 6.18, other workers running (load and CPU PSI recorded per batch)
metrics:
  processes: 294
  profiled_processes: 60
  errors: 0
  c5_l50_cpu_p95_seconds:
    status: 0.68
    register: 7.52
    delegate: 15.29
    review_request: 10.76
    wait_worker: 0.72
    merge_status: 0.64
  c5_l50_wall_p95_seconds:
    status: 1.68
    register: 66.54
    delegate: 74.20
    review_request: 50.68
    wait_worker: 0.97
    merge_status: 0.66
  c5_l50_registry_cpu_seconds_at_p95:
    status: 0.26
    register: 6.75
    delegate: 14.15
    review_request: 9.88
    wait_worker: 0.40
    merge_status: 0.31
  c5_l50_registry_cpu_share_at_p95:
    status: 0.38
    register: 0.90
    delegate: 0.93
    review_request: 0.92
    wait_worker: 0.56
    merge_status: 0.49
  c5_l50_delegate_registry_reads_p50: 123
  c5_l50_delegate_registry_bytes_read_p50: 3469000000
  c5_l50_delegate_lock_wait_p95_seconds: 55.76
  c5_l50_delegate_registry_hold_p95_seconds: 14.78
  metrics_on_instructions_increase:
    status: 0.008
    register: 0.005
    delegate: 0.003
    review_request: 0.003
    wait_worker: 0.008
    merge_status: 0.008
  metrics_on_page_faults_delta:
    reviewed_90eb8c7c8: {status: 5758, wait_worker: 5321, merge_status: 5765}
    before_e3b55f136: {status: 2940, wait_worker: 2924, merge_status: 2830}
    this_a5af05993: {status: -25, wait_worker: 266, merge_status: -3}
  metrics_on_cpu_p50_increase:
    reviewed_90eb8c7c8: {status: 0.123, wait_worker: 0.141, merge_status: 0.153}
    this_a5af05993_pass_a: {status: 0.041, wait_worker: 0.013, merge_status: 0.026}
    this_a5af05993_pass_b: {status: 0.068, wait_worker: 0.068, merge_status: 0.065}
  full_registry_parse_python_seconds: 0.053
  full_registry_parse_rust_seconds: 0.034
artifacts:
  run_dir: knowledge/runs/run-i2931-parent-cli-profile-baseline
  rows: knowledge/runs/run-i2931-parent-cli-profile-baseline/rows-branch-c5.jsonl
  summary: knowledge/runs/run-i2931-parent-cli-profile-baseline/summary-branch.json
  profile: knowledge/runs/run-i2931-parent-cli-profile-baseline/profile-branch.json
  main_summary: knowledge/runs/run-i2931-parent-cli-profile-baseline/summary-main.json
  main_rows: knowledge/runs/run-i2931-parent-cli-profile-baseline/rows-main.jsonl
  overhead_rows: knowledge/runs/run-i2931-parent-cli-profile-baseline/rows-overhead-b1.jsonl
  counters: knowledge/runs/run-i2931-parent-cli-profile-baseline/counters.jsonl
  tables: knowledge/runs/run-i2931-parent-cli-profile-baseline/tables.py
  primitives: knowledge/runs/run-i2931-parent-cli-profile-baseline/primitives.jsonl
  host_metrics: knowledge/runs/run-i2931-parent-cli-profile-baseline/host-metrics.jsonl
  repro: knowledge/runs/run-i2931-parent-cli-profile-baseline/repro.sh
parents: []
relations: []
papers: []
tags: [profiling, rust]
---

## 目的

親CLIのどこでCPU時間を使っているかを部品の単位まで測り、Rustへ置き換える部品を決める（#2931、親 #2903）。並行する5親でのp95を基準にした。PR #2946 の正式レビュー（major 6件）を受けて、計測を直してから全体を測り直した。この版の値が、C5・C6（#2903）の比較の基準になる。

外部の待ちについての事実は、#2891 に共有した（[#2891 のコメント](https://github.com/Motoki0705/tennis-lab/issues/2891#issuecomment-7260678046)）。そのコメントの値は測り直す前のものだが、測り直しても同じことが言える（実ホストで304は0件、statusの壁時計の大半はGitHubの待ち、書込み系の壁時計はGitHubの遅延にほとんど依存しない）。

## 計測の方法

- driverは `tests/benchmarks/agents_ops/parent_profile.py`。計測した版（`a5af05993`）と同じcommitのdriverで測った。summaryに、driverのpath・SHA-256・revisionを記録している。`--checkout` の版を、linkedでないshared cloneに展開する。展開するのは `.agents/ops` と `src/utils` だけ。各プロセスは実際の `ops-code.lock` を共有で取り、実際のbare originと実際のflockを使う。`systemd-run`・`systemctl` はfakeで、呼出を記録して0を返す。
- GitHubはプロセス内のfake HTTP serverで、要求ごとに既存のfake-gh scenarioを実行する。scenarioの実行はlockで直列化し、注入する遅延（0・50・200 ms）はlockの外で待つ。GETにはETagを付け、`If-None-Match` には304を返す。TLSは使わない。
- 合成state: 親記録68件。計測用の親10件と、実ホストの分布を写した58件。合計28.19 MB、最大9.94 MB。実ホストのregistryの件数とbytesだけを読み、規模を合わせた（68件、28.23 MB、最大9.96 MB）。実データはコピーしていない。
- 代表コマンド: `status`、`register`、`delegate`、`review-request`、`wait-worker`（`--timeout 0.5` の1周期で、終了コード124）、`merge-status`。並行Nでは、N個の親が同じコマンドを同時に起動する。各batchの前に、stateを同じseedへ戻す。
- 時計は1種類に揃えた。壁時計は、driverがプロセスを `Popen` してから `wait4` で回収するまで。CPU時間は、`wait4` で得たuserとsystemの合計（子プロセスを含む）。部品ごとの内訳は metrics v2 の `components` で、main threadの排他的な区間ごとのCPU時間。`interpreter_startup` は入口の最初の文までのCPU時間、`unattributed` は残りのPython処理、「子のCPUと終了処理」は `wait4` のCPU時間からmetricsの行が数えたCPU時間を引いた残り。
- percentileは線形補間。「5親p95」の内訳には、c5・遅延50 ms・warmの各コマンド15プロセスのうち、CPU時間で順位がp95にあたる1プロセス（nearest rank）を使った。全プロセスの平均も記録し、p95の値とほぼ同じだった。
- 計測のon/off比較（c1・遅延0 ms・warm）は、他の条件と別に集計する。各repeatで、計測あり・なしを交互に起動する。
- 関数プロファイル（cProfile）は別のbatch（c5・遅延50 ms、各コマンド5プロセス）で、CPU時計（main threadの `thread_time`）と壁時計（`perf_counter`）の2回取った。部品の割合にはCPU時計を使い、待ちの割合には壁時計を使う。cProfileはプロセスのCPU時間を、CPU時計で2.6〜5.5倍、壁時計で1.3〜2.3倍に膨らませる（同じ条件のp50の比）。CPU時計は呼出1回ごとに時計を読むので、呼出の多い関数ほど割合が大きく出る。そのため、関数プロファイルの値は割合の目安にだけ使う。builtinとcomprehensionの時間は、呼出元の部品へ按分した。
- 計測の負荷は、CPU時間に加えて、ハードウェアカウンタで測った（`counters.py`）。`perf_event_open` で、user空間の命令数とcycle数、page fault数を、子プロセスを含めて数える。命令数はホストの負荷に依存しない。
- 各batchの開始時と終了時に、loadavgとCPU PSIを記録した（`summary-*.json` の `pressure_*` と各batch）。
- Rustとの比較: 同じseedの68件について、Python（`json.loads` と実際の `unique_object` hook）と Rust（serde_json 1.0.149 の `Value` へ、重複keyを拒むVisitorでparse）で、全件の読込・decode・parse・複製・比較と、最大の記録のserializeを測った。それぞれ5回のうちの最小値で、プロセスのCPU時間。

この節以降の表は、すべてrunの保存ファイルから `tables.py` で再計算できる（手順は `repro.sh`）。

## 結果

### 5親（c5・遅延50 ms・warm、各15プロセス）

| コマンド | CPU p50 / p95 (s) | 壁時計 p50 / p95 (s) | GitHub要求 p50 | registry索引の読込 p50 | registryの読込量 p50 | lock待ち p95 (s) | peak RSS p95 |
|---|---|---|---|---|---|---|---|
| status | 0.65 / 0.68 | 1.65 / 1.68 | 19 | 2 | 56 MB | 0 | 144 MiB |
| register | 6.33 / 7.52 | 32.47 / 66.54 | 17 | 48 | 1,354 MB | 52.11 | 177 MiB |
| delegate | 13.81 / 15.29 | 66.03 / 74.20 | 57 | 123 | 3,469 MB | 55.76 | 172 MiB |
| review-request | 10.39 / 10.76 | 49.51 / 50.68 | 44 | 99 | 2,792 MB | 37.55 | 173 MiB |
| wait-worker | 0.70 / 0.72 | 0.93 / 0.97 | 0 | 3 | 85 MB | 0 | 144 MiB |
| merge-status | 0.61 / 0.64 | 0.63 / 0.66 | 0 | 2 | 56 MB | 0 | 144 MiB |

- エラーは、計測した294プロセスと、プロファイルを取った60プロセスで0件だった。
- 書込み系は、batchごとのばらつきが大きい。3つのbatchの、壁時計とCPU時間の範囲（秒）は次のとおり。
  - register: 30.0〜31.4と5.42〜6.33、31.2〜33.1と5.79〜6.95、64.0〜66.5と7.36〜7.52。
  - delegate: 65.7〜66.3と13.62〜14.00、73.7〜74.3と15.06〜15.42、62.2〜62.6と12.88〜13.36。
  - review-request: 49.3〜49.7と10.31〜10.45、48.0〜48.5と10.21〜10.29、50.2〜50.8と10.67〜10.76。
- registerの壁時計p95（66.54 s）は、3つ目のbatchから来ている。このbatchの間に、他のworkerでloadが6.4から15.6へ上がった。`registry:ex` の保持が9〜17 s（他のbatchでは5〜6.5 s）に延び、`ownership:ex` の待ちが31〜49 s（他では19〜22 s）になった。
- 他のc5・遅延50 msのbatchでは、開始時のCPU PSI avg10は中央値1.2%、最大12%だった。

### 5親p95の部品別CPU時間

単位は秒、括弧内はプロセスのCPU時間に対する割合。

| 部品 | status | register | delegate | review-request | wait-worker | merge-status |
|---|---|---|---|---|---|---|
| registryの読込・parse・比較・複製・検証・保存 | 0.26 (38%) | 6.75 (90%) | 14.15 (93%) | 9.88 (92%) | 0.40 (56%) | 0.31 (49%) |
| GitHub HTTP client | 0.02 (3%) | 0.03 (0%) | 0.09 (1%) | 0.06 (1%) | 0 | 0 |
| GitHub応答の処理（decode・redact・cache_copy） | 0.00 (1%) | 0.01 (0%) | 0.02 (0%) | 0.01 (0%) | 0 | 0 |
| import | 0.16 (24%) | 0.19 (2%) | 0.13 (1%) | 0.14 (1%) | 0.17 (24%) | 0.18 (28%) |
| interpreterの起動 | 0.03 (5%) | 0.04 (1%) | 0.03 (0%) | 0.03 (0%) | 0.04 (6%) | 0.04 (7%) |
| 子プロセスの起動と待ち | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| その他のPython（unattributed） | 0.16 (23%) | 0.43 (6%) | 0.76 (5%) | 0.45 (4%) | 0.05 (7%) | 0.05 (8%) |
| 子のCPUと終了処理 | 0.04 (6%) | 0.08 (1%) | 0.06 (0%) | 0.18 (2%) | 0.05 (8%) | 0.05 (8%) |
| 合計 | 0.68 | 7.52 | 15.24 | 10.76 | 0.72 | 0.63 |
| 壁時計 | 1.67 | 66.54 | 74.30 | 50.64 | 0.96 | 0.66 |

- registryの内訳（秒）:
  - delegate: parse 8.48、ファイルの読込とdecode 4.43、読込の残り 0.55、比較 0.50、deepcopy 0.18。
  - register: parse 3.85、読込とdecode 1.98、deepcopy 0.50。
  - review-request: parse 5.80、読込とdecode 3.13。
- 測り直す前より、importが0.21〜0.26 sから0.13〜0.19 sに減った。計測の負荷を直したため（「計測の負荷」の節）。

関数プロファイル（c5・遅延50 ms）。CPU時計・壁時計での割合の上位:

| コマンド | CPU時計 | 壁時計 |
|---|---|---|
| delegate | JSONのparse 52%、deepcopy 15%、ファイル操作 8% | 親CLIのコード 78%（ほぼ `flock` の待ち）、JSONのparse 11% |
| register | deepcopy 45%、JSONのparse 27%、掲示板（`ops.board`）9% | 親CLIのコード 77%（`flock` の待ち）、JSONのparse 8% |
| review-request | JSONのparse 50%、deepcopy 20% | 親CLIのコード 78%（`flock` の待ち）、JSONのparse 11% |
| status | worker logの検査 17%、ファイル操作 16%、JSONのparse 12%、正規表現のcompile 8% | GitHubの通信 38%、JSONのparse 10% |
| wait-worker | JSONのparse 27%、import 19%、正規表現のcompile 19% | JSONのparse 24%、親CLIのコード 22%、import 16% |
| merge-status | JSONのparse 24%、import 19%、正規表現のcompile 17% | JSONのparse 22%、import 20% |

- 書込み系では、壁時計の割合の約8割が `flock` の待ちで、CPU時計ではparseとdeepcopyが上位になる。前の版の表は壁時計だけを使っていたので、この区別がなかった。
- プロファイルのbatchは、他のworkerの負荷と重なった（開始時のCPU PSI avg10が40〜57%、load約31〜33）。

### 条件による変化

CPU p95 / 壁時計 p95（秒）。

| コマンド | c1・50 ms | c5・0 ms | c5・50 ms | c5・200 ms | c10・50 ms | c5・50 ms・cold |
|---|---|---|---|---|---|---|
| status | 0.62 / 1.63 | 0.81 / 0.92 | 0.68 / 1.68 | 0.82 / 4.67 | 0.79 / 1.82 | 1.06 / 2.11 |
| register | 5.62 / 7.62 | 7.05 / 31.70 | 7.52 / 66.54 | 6.66 / 45.54 | 7.17 / 70.60 | 6.79 / 33.43 |
| delegate | 12.42 / 15.50 | 15.25 / 72.58 | 15.29 / 74.20 | 14.37 / 68.44 | 16.95 / 162.45 | 15.01 / 70.87 |
| review-request | 10.13 / 12.50 | 12.01 / 56.07 | 10.76 / 50.68 | 13.01 / 61.43 | 13.43 / 125.58 | 10.48 / 48.31 |
| wait-worker | 0.51 / 0.82 | 0.73 / 0.94 | 0.72 / 0.97 | 0.77 / 0.98 | 0.78 / 1.26 | 0.75 / 1.05 |
| merge-status | 0.45 / 0.46 | 0.66 / 0.67 | 0.64 / 0.66 | 0.62 / 0.67 | 0.70 / 1.19 | 0.72 / 0.73 |

- c1・50 msのbatchは静かなホストで測った（開始時のCPU PSI avg10 0%、load 4.7以下）。c1のCPU p50は、status 0.60、register 5.55、delegate 12.39、review-request 10.10、wait-worker 0.51、merge-status 0.45 s。
- c10・50 msは、開始時のCPU PSI avg10が最大9%、load最大13だった。
- delegateは `registry:ex` を62回取る。待ちのp95は、c1で0.0004 s、c5で55.8 s、c10で142.0 s。保持のp95は11.8・14.8・16.3 s。
- c5・0 msのregisterでは、`ownership:ex` の待ちのp95が20.7 s、保持のp95が5.8 s。
- registerのGitHub要求数（p50）は、c1で34、c5・c10で17だった。並行時は1プロセスだけが34になる。差は `GET issues/:n` の回数で、原因は調べていない。

### mainとの比較

同じdriverで main（`6f80e1763`）を c1・c5・c10（遅延50 ms・warm）で測った。branchの後、06:36〜06:53 JSTの静かなホスト（開始時のCPU PSI avg10が3%以下、load 8.5以下）で測った。CPU p50 / 壁時計 p50（秒）。

| コマンド | main c1 | branch c1 | main c5 | branch c5 | main c10 | branch c10 |
|---|---|---|---|---|---|---|
| status | 0.65 / 1.65 | 0.60 / 1.59 | 0.70 / 1.70 | 0.65 / 1.65 | 0.79 / 1.89 | 0.77 / 1.77 |
| register | 6.06 / 8.13 | 5.55 / 7.57 | 5.85 / 31.27 | 6.33 / 32.47 | 5.81 / 60.65 | 6.83 / 68.45 |
| delegate | 13.31 / 16.40 | 12.39 / 15.42 | 13.52 / 64.65 | 13.81 / 66.03 | 13.58 / 128.45 | 16.81 / 161.70 |
| review-request | 10.95 / 13.36 | 10.10 / 12.47 | 11.03 / 52.03 | 10.39 / 49.51 | 11.01 / 102.55 | 13.37 / 124.88 |
| wait-worker | 0.54 / 0.83 | 0.51 / 0.82 | 0.66 / 0.89 | 0.70 / 0.93 | 0.71 / 1.04 | 0.74 / 1.20 |
| merge-status | 0.47 / 0.49 | 0.45 / 0.46 | 0.56 / 0.57 | 0.61 / 0.63 | 0.61 / 0.74 | 0.67 / 1.03 |

- GitHub要求数（p50）は、すべての条件で同じだった。
- 計測なしの命令数は、mainとbranchで0.1%以内の差だった（次の節のカウンタ）。CPU時間の差は、計測の負荷とホストの負荷による。
- branchのc10は、他のworkerの負荷と重なった（開始時のCPU PSI avg10が最大9%、load最大13）。c10の書込み系の差（registerで+18%、delegateで+24%）は、そのためと考えられる。
- 測り直す前の比較（前の版のこのnode）では、mainを静かなホストで、branchを負荷の下で測っていた。今回のc1とc5は、branchのc5の一部のbatch（「5親」の節）を除いて、どちらも静かなホストで測った。

### 計測の負荷

レビューの時点の版（`90eb8c7c8`）では、計測を有効にすると、短い3コマンドのCPU時間が12〜15%増えていた。前の版のこのnodeは、この増加を「約0.07 s、`urllib3.util.url` の正規表現のcompileが延びる、仕組みは未特定」と書いていた。原因と直し方は次のとおり。

- 原因はCPython 3.11のframe stackの扱い。
  - CPython 3.11は、Pythonのframeを16 KiBのchunkに置く。chunkの最初のframeが返ると、そのchunkはすぐに解放（munmap）される。
  - そのため、chunkの境界をまたいで呼び出す繰返しは、呼出ごとに新しいchunkをmmapし、page faultを起こす（このホストで1回約15 µs）。
  - 計測の枠（`run_cli` の区間と、importの計時）がframeを足したことで、import中の繰返しの呼出（`urllib3.util.url` のmodule本体の正規表現のcompileなど）が境界をまたいだ。
  - chunkはmmapで直接取るので、`PYTHONMALLOC=malloc` や `GLIBC_TUNABLES` では変わらない。
- 直し方は2段階。
  - `5496f4149`: importの計時を、`builtins.__import__` のhookから、`sys.meta_path` の先頭のfinderに替えた。読込済みmoduleのimportは費用0になり、page faultの増加は約5,800回から約2,900回に減った。
  - `a5af05993`: 有効時の `run_cli` は、コマンドを `run_on_own_stack` の上で動かす。この関数はvalue stackを512 KiB分宣言するので、CPythonは新しい1 MiBのchunkを割り当てる。コマンドのframeは残りの半分に積まれ、境界をまたがない。宣言しただけの領域には触れないので、page faultは増えない。無効時は、これまでどおりframeを足さずに動かす。
- 回帰試験:
  - `test_own_stack_keeps_a_loop_at_a_chunk_boundary_from_faulting`: 深さを0〜299と変えて繰り返し呼び出す。普通の関数では、境界の深さで呼出回数以上のfaultが出る。`run_on_own_stack` の上では呼出回数の1/10未満。
  - `test_own_stack_passes_arguments_results_and_errors`。
  - 入口の統合試験: 有効時だけ `run_on_own_stack` の上で動く。

ハードウェアカウンタ（`counters.jsonl`）。c1・遅延0 ms・warm、実寸のstateで、計測なし・ありを交互に3組測った中央値。命令数はuser空間で、ホストの負荷に依存しない。page faultはuser空間とkernelの合計。

| コマンド | レビュー時（`90eb8c7c8`） | 直す前（`e3b55f136`） | この版（`a5af05993`） | main（v1の計測） |
|---|---|---|---|---|
| status | 命令 +0.5%、fault +5,758 | +1.0%、+2,940 | +0.8%、−25 | −0.0%、+0 |
| merge-status | +0.6%、+5,765 | +0.8%、+2,830 | +0.8%、−3 | +0.0%、+4 |
| wait-worker | +0.5%、+5,321 | +0.7%、+2,924 | +0.8%、+266 | +0.1%、+3 |
| register | — | — | 命令 +0.5% | −0.0% |
| delegate | — | — | +0.3% | −0.2% |
| review-request | — | — | +0.3% | −0.1% |

- どの版でも、命令数の増加は1%以下だった。レビュー時のCPU時間の増加のほとんどは、page faultとその処理（system時間、+0.06〜0.07 s）だった。
- この版では、page faultの増加はほぼ0になった。
- 計測なしの命令数は、この版とmainで0.1%以内の差だった（status 3,268・3,258百万、delegate 106,288・106,289百万）。
- 書込み系のpage faultは、同じ版の中でも±1.8万回ほどばらつく（mallocの使い方による）。表には載せていない。
- cycle数とCPU時間は、ホストの負荷で変わる。版ごとに測った時刻が違う（load 16から1まで）ので、表には載せていない（`tables.py` が出す）。

CPU時間（c1・遅延0 ms・warm、各roundで計測なし・ありを交互に5組）。p50（秒）、括弧内は増加率と、page fault p50の差。2つのpassは別々に集計した。

| コマンド | pass a: この版 | pass a: main | pass b: レビュー時 | pass b: 直す前 | pass b: この版 | pass b: main |
|---|---|---|---|---|---|---|
| status | 0.606 / 0.631（+4.1%、+114） | 0.630 / 0.615（−2.3%、0） | 0.576 / 0.647（+12.3%、+5,758） | 0.581 / 0.616（+6.1%、+3,026） | 0.640 / 0.684（+6.8%、+120） | 0.660 / 0.663（+0.4%、0） |
| merge-status | 0.470 / 0.482（+2.6%、+10） | 0.458 / 0.465（+1.5%、+1） | 0.444 / 0.512（+15.3%、+5,759） | 0.435 / 0.482（+10.7%、+2,934） | 0.559 / 0.595（+6.5%、+10） | 0.477 / 0.486（+1.7%、0） |
| wait-worker | 0.546 / 0.553（+1.3%、+39） | 0.539 / 0.538（−0.1%、−1） | 0.514 / 0.587（+14.1%、+5,802） | 0.514 / 0.551（+7.2%、+2,842） | 0.662 / 0.707（+6.8%、+68） | 0.599 / 0.580（−3.1%、−56） |

- pass a（06:32〜06:36 JST）は、開始時のCPU PSI avg10が1%以下、load約7.5だった。
- pass b（08:02〜08:09 JST）では、loadが途中で上がった。レビュー時と直す前の1回目のroundはload 1〜2、この版のroundはload 3.6〜7.1、CPU PSI最大6%だった。
- CPU時間で見た計測の負荷は、レビュー時の12〜15%から、この版では1〜7%に減った。この版の値はpassとroundで1〜8%とばらつく。同じ条件のmain（v1の計測）でも−3〜+2%ばらつく。
- 負荷に依存しない命令数（+0.3〜0.8%）とpage fault（ほぼ0）から見ると、計測そのものの費用は約1%と考えられる。
- 測り直したBaselineの各batchでも、計測なし・ありを交互に3組測った（c1・遅延0 ms、全6コマンド）。CPU p50の差は−6.6〜+4.5%で、page faultの差は短いコマンドで±100回以下だった。

### 実ホスト（読取専用のコマンド）

2026-11-30（06:2x JST）に、実ホストで `status` と `merge-status` を3回ずつ、`PARENT_METRICS_FILE` を付けて実行した。版はこのrunの `a5af05993` で、linked worktreeから、親 #2903 に対して実行した。2つのコマンドがstateを書き換えないことは、前の版でコードと小さなbench（実行の前後でstate以下の全ファイルの大きさ・mode・mtime・SHA-256が同じ）で確かめてある。実行中は他のworkerが動いていて、loadは15.3〜16.0だった。

| コマンド | CPU (s) | 壁時計 (s) | registry | import | GitHub client・応答の処理 | その他のPython | GitHub要求 | GitHubの待ち (s) |
|---|---|---|---|---|---|---|---|---|
| status | 2.72〜3.34 | 15.83〜18.50 | 0.40〜0.48 | 0.19〜0.23 | 0.35〜0.40 | 1.69〜2.34 | 31（304は0） | 13.14〜13.43 |
| merge-status | 0.72〜0.75 | 0.50〜0.61 | 0.43〜0.45 | 0.18〜0.20 | 0 | 0.07〜0.08 | 0 | 0 |

- どちらも、registryを2回全件読んだ（記録136回、57.5 MB）。
- 進行状態の読込が `files.progression_state` に入るようになった。merge-statusは1回（12.8 KB）、statusは5回（311 KB）。
- merge-statusは `ops-code:sh` と `registry:sh` を2回ずつ記録した（`consistent_snapshot` の読込）。statusは `snapshot()` でlockを取らずに読むので、lockの記録はない。linked worktreeから実行したので、入口のguardもlockを取らない（`guard_interactive_cli` の仕様）。
- statusの壁時計の73〜83%がGitHubの待ち（31要求、TLSあり）だった。304の応答は0件だった。
- 前の版（`bca80dcc3`、静かなホスト）では、statusのCPUは1.86〜1.91 s、その他のPythonは1.07〜1.10 sだった。今回は、ホストの負荷と、親 #2903 の記録（子issue・コメント）が増えた分を含む。どちらの寄与が大きいかは分けていない。
- 前の版のcProfile（1回）では、statusのその他のPythonの主な内訳は次のとおりだった。
  - コメントの記録（`parent/comment_journal.py`）の `entries()` が22回呼ばれ、そのたびに同じ記録を読み直す。合計で約1.1万回ファイルを開く。
  - decision logの描画（`decision_logs/projection.render` 191回）の中で、`worker_logs/safety.check` が約4.2万回、再帰的に文字列を調べる。
  - `issues/transport.redact` が文字列ごとに環境変数を読み、`os.environ.get` が約13万回になる。
  - decision logの検証（`decision_logs/schema.validate_record`）で、`copy.deepcopy` が約27万回。

### registryの基本操作: PythonとRust

測り直す前のBaseline（`de541b2b6`）のseedで、2026-11-30に測った（このrunのseedとは、件数と最大の記録が同じで、合計が2.7 KB少ない）。5回のうちの最小のCPU時間（秒）。

| 操作 | Python | Rust | 比 |
|---|---|---|---|
| 全件のファイル読込 | 0.0042 | 0.0039 | 1.1 |
| 全件のUTF-8 decode | 0.0220 | 0.0130 | 1.7 |
| 全件のparse（重複keyの検査あり） | 0.0531 | 0.0337 | 1.6 |
| 全件のparse（検査なし、Pythonのみ） | 0.0412 | — | — |
| 全件の複製（deepcopy・clone） | 0.0308 | 0.0055 | 5.6 |
| 全件の比較 | 0.0008 | 0.0029 | 0.3 |
| 最大の記録のserialize（indent 2・sorted keys） | 0.0178 | 0.0090 | 2.0 |

Pythonの `json` はC実装なので、同じ処理をRustにしても、parseとdecodeは1.6〜1.7倍しか速くならない。`unique_object` hookはparseを約1.3倍遅くしている。Pythonの比較が速いのは、deepcopyした側が元の文字列を共有するため。実際のCLIは別々にparseした2つを比べ、1回約0.004 s（delegateで0.50 s / 約123回）かかっている。

## 考察 / Findings

### 観察

- 書込み系（register・delegate・review-request）では、CPU時間の90〜93%がregistryの読込・parse・比較・複製だった。delegateは1回の実行で28 MBのregistryを約123回読み直し、3.47 GBを読む。
- 読み直しの回数は、GitHubへの要求の数で決まる。`parent/github.py` の `io_scope()` は、要求ごとに `Store.unlocked_read()` に入る。`unlocked_read()` は、lockを手放す前と取り直した後に `read_data()` で全記録を読み、全体を比べる。どちらの読込も `registry:ex` を持ったまま行う。費用は「要求数 × stateの大きさ」に比例する。
- 1回の全件読込とparseは、Pythonで約0.08 s（読込・decode・hook付きparse）。delegateのregistry 14.15 sは、その約123回分と比較・複製でほぼ説明できる。
- 5親の壁時計は、CPU時間の4〜9倍だった。待ちのほとんどはlock待ちで、他の親が `registry:ex` を持ってCPUを使っている時間。遅延を0・50・200 msと変えても、delegateの壁時計p95は73・74・68 sでほとんど変わらなかった。10親では、delegateの壁時計p95が162 sになった。
- 読取系（status・merge-status・wait-worker）はCPU 0.6〜0.7 s。registry（全件を2〜3回読む）が38〜56%、importと起動が29〜35%だった。opsの `__pycache__` がないと、importが平均0.14〜0.18 sから0.29〜0.37 sに増えた。
- 実ホストのstatusでは、registryは0.40〜0.48 s（CPU時間の14〜16%）で、その他のPythonが1.7〜2.3 s（62〜70%）だった。同じコメントの記録の読み直し、decision logの描画と検査、redactでの環境変数の読込など、同じ処理の繰返しが多い（前の版で調べた内訳）。合成benchの親は小さいので、この部分を小さく見積もっている。
- 計測を有効にしても、どのコマンドでも命令数の増加は0.3〜0.8%だった。レビュー時の版では、短いコマンドでCPU時間が12〜15%増えていた。原因はCPython 3.11のframe stackの扱いで、計測の枠がframeを足すことで、import中の繰返しの呼出がchunkの境界をまたぎ、page faultが約5,800回増えていた。importの計時の直し方を替えて約2,900回に、コマンドを専用のchunkで動かして約0回にした（「計測の負荷」の節）。

### 仮説

- registryの読み方を直せば、書込み系のCPU時間は9〜13分の1になる。変化の検出をfile単位のfingerprint（device・inode・size・mtimeとcontentのhash）に替え、要求ごとの全件読込と全体の比較をやめる、という直し方を想定した。lockの保持もCPU時間とともに縮むので、5親の壁時計は、自分のCPU時間・GitHubの待ち・他の親の短い保持の合計（数秒）になるはず。この見込みはまだ測っていない。
- 上の改善のほとんどは読み方を直すことによるもので、言語によるものではない。同じ読み方をPythonで実装した場合と比べると、Rustで減るのは1コマンド約0.04 s（全件の読込とparseを1回、最大の記録の保存を1回とした場合、Python 0.097 s、Rust 0.060 s）。Rustの利点が大きくなるのは、stateが今より大きくなった場合と、Rustの入口がPythonの起動とimportを通らない場合。

## Rust化の提案

Rust版は読み方の問題も直すことを前提にした。CPU割合は、5親（c5・遅延50 ms・warm）のp95のプロセス。

| 部品 | 5親p95でのCPU割合 | 判断 | 理由 |
|---|---|---|---|
| registry store（読込・重複keyの検査・変化の検出・snapshot・保存） | 書込み系90〜93%、読取系38〜56% | Rust化する（第一候補） | CPUの大半で、lockの保持時間の大半でもある。並行時の壁時計を決めている |
| GitHub応答の処理（decode・redact・cache_copy） | 0〜1% | Rust化しない | 小さい |
| GitHub HTTP client のCPU | 0〜3% | Rust化しない | 小さい |
| GitHubの待ち | CPUではない | 対象外 | 外部の遅延。要求の数を減らして直す（#2891） |
| lockの待ち | CPUではない | 直接は対象外 | 原因はregistryのCPU。registry storeを直すと縮む |
| import・interpreterの起動 | 読取系29〜35%、書込み系1〜3% | 部品のRust化では減らない | Pythonの入口を通る限り残る。launcher `tl` と、版を作るときのbytecodeの事前生成で扱う |
| その他のPython（unattributed） | 4〜23% | Rust化しない | 合成benchでは1か所に集中していない |
| 実ホストのstatusのその他のPython（コメントの記録・decision logの描画と検査・redact） | 実ホストのstatusで62〜70%（合成benchにはほぼない） | Rust化しない。先にPythonで回数を減らす | 同じものを繰り返し読む・調べる処理で、問題は言語ではなく回数 |

registry storeに求めるもの:

- 要求ごとの全件読込をやめる。lockを手放す前と取り直した後の比較は、file単位のfingerprintで行う。
- 読込は索引と対象の記録だけにする（遅延読込）。Python側に返すのも、コマンドが使う記録だけにする。全記録をPythonの辞書として受け取ると、Python側のparseが残る。
- 重複keyの検査はparserの中で行う（Pythonの `object_pairs_hook` を通さない）。
- deepcopyで保存前の状態を残して差分を取る方法をやめ、変更した記録だけをserializeする。

見込み（5親p95のCPU時間、秒）。registry以外は今の値のまま、registryを「全件の読込・decode・parseを1回と、最大の記録の保存を1回」に置き換えた（Rust 0.060 s、Python 0.097 s）。

| コマンド | 今 | 見込み（Rust） | 倍率 | 読み方だけ直したPython版 |
|---|---|---|---|---|
| status | 0.68 | 0.48 | 1.4 | 0.52 |
| register | 7.52 | 0.83 | 9.0 | 0.87 |
| delegate | 15.24 | 1.15 | 13.3 | 1.18 |
| review-request | 10.76 | 0.94 | 11.4 | 0.98 |
| wait-worker | 0.72 | 0.38 | 1.9 | 0.41 |
| merge-status | 0.63 | 0.38 | 1.7 | 0.42 |

読取系で残るCPU時間の大半（0.2〜0.3 s）はimportと起動。読取系を速くするには、registry storeより、launcherとbytecodeの事前生成が効く。実際の親のstatusでは、その他のPython（約2 s）を先に減らす必要がある。

## summary.mdとの関係

`parent_cli` はこのノードで新しく登録したtaskで、summary.mdにはまだ節がない。summary.mdは文字数の上限（20,000字）に達しているため、このノードでは節を足していない（`summary_impact: none`）。節の追加と、そのための整理は担当親に任せた。

## 制約と未確認事項

- ホストの負荷: 他のworkerと同時に測った。各batchの負荷は記録してあり、上の各節に書いた。書込み系のp95は、batch 1つの負荷で大きく変わる（registerの壁時計p95）。C5・C6で比べるときは、batchごとの値と負荷も比べる必要がある。
- 前の版のBaseline（`de541b2b6`）との比較: c5・遅延50 msのCPU p95 / registry / 壁時計p95は、register 6.14 / 5.10 / 31.62 s → 7.52 / 6.75 / 66.54 s、delegate 14.11 / 12.99 / 67.11 s → 15.29 / 14.15 / 74.20 s、review-request 11.28 / 10.23 / 52.88 s → 10.76 / 9.88 / 50.68 s。前の版の壁時計は、metricsの `process_elapsed_seconds` から取った（その版のdriverの `wall_*` は31.77・67.26・53.03 s）。この差の大部分は負荷による。計測なしの命令数はmainとこの版で差が0.1%以内で（「計測の負荷」の節）、コマンドの処理そのものは変わっていない。
- benchの親は小さい（子issue・PR・worker・commentの数が少ない）。実ホストのstatusでは、GitHub要求が31（benchは19）、その他のPythonが1.7〜2.3 s（benchは0.16 s）だった。書込み系も、実際の親ではその他のPythonが大きい可能性がある。
- fake GitHubはTLSを使わず、scenarioの実行も直列。HTTP clientのCPUは実際より小さい。
- 「cold」で消したのはopsの `__pycache__` だけ。標準libraryとsite-packagesのbytecodeは残した。
- `/proc/self/stat` の起動時刻は10 ms単位。
- 見込みの表は、registryのRust化で `unattributed` が変わらないと仮定した。読み方を直した版で、壁時計とあわせて測り直す必要がある。
- 入口は、計測の有効・無効を判定する前に、開始時刻として時計を2つ読む（`_STARTED`）。それ以外の時計とlockの記録は、有効なときだけ行う。
- 計測を無効にしたコマンドも、同じframe stackのchunk境界の問題を持ちうる（計測とは別に、コードの変更でframeの深さが変わると起きる）。今回は、計測の枠がずらした分だけを直した。
- registerのGitHub要求数がc1とc5で違う理由は調べていない。

## 再現

`repro.sh` に、Baseline・計測のon/off・mainとの比較・ハードウェアカウンタ・基本操作・実ホストのコマンドを置いた。表は `tables.py` で、保存した行から再計算できる。RustのsourceはGitHubの #2931 の結果コメントに載せた（knowledgeのrunには `.rs` を置けない）。
