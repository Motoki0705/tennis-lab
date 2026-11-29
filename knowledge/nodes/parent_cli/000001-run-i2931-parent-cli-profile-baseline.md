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
  revision: de541b2b6cf8ed2043077871838089cff98595cf
  revision_before_reword: 974ae7266ba3e01f016c87650c7746432dbe9df9
  tree: 7a178f87b7ac1e0c4fe76bc1bb4684c062f6cf9e
  main_revision: 6f80e1763f76f01d2e07d49ac281e3d6561f60c7
  driver: tests/benchmarks/agents_ops/parent_profile.py
  state_records: 68
  state_total_bytes: 28194894
  state_max_bytes: 9944642
  commands: [status, register, delegate, review-request, wait-worker, merge-status]
  conditions: ['5:50:warm:3', '5:0:warm:1', '5:200:warm:1', '5:50:cold:1', '1:50:warm:3', '10:50:warm:1']
  no_metrics_repeats: 3
  profile_batch: c5 l50 warm, 5 processes per command
  python: 3.11.15
  cpus: 12
  host: WSL2 Linux 6.18, other workers running (load and CPU PSI recorded)
metrics:
  processes: 324
  errors: 0
  c5_l50_cpu_p95_seconds:
    status: 0.80
    register: 6.14
    delegate: 14.11
    review_request: 11.28
    wait_worker: 0.80
    merge_status: 0.62
  c5_l50_wall_p95_seconds:
    status: 1.73
    register: 31.62
    delegate: 67.11
    review_request: 52.88
    wait_worker: 1.03
    merge_status: 0.58
  c5_l50_registry_cpu_share_at_p95:
    status: 0.38
    register: 0.85
    delegate: 0.93
    review_request: 0.93
    wait_worker: 0.52
    merge_status: 0.48
  c5_l50_delegate_registry_reads_p50: 123
  c5_l50_delegate_registry_bytes_read_p50: 3469000000
  c5_l50_delegate_lock_wait_p95_seconds: 49.97
  c5_l50_delegate_registry_hold_p95_seconds: 13.51
  full_registry_parse_python_seconds: 0.053
  full_registry_parse_rust_seconds: 0.034
artifacts:
  run_dir: knowledge/runs/run-i2931-parent-cli-profile-baseline
  summary: knowledge/runs/run-i2931-parent-cli-profile-baseline/summary-branch.json
  main_summary: knowledge/runs/run-i2931-parent-cli-profile-baseline/summary-main.json
  primitives: knowledge/runs/run-i2931-parent-cli-profile-baseline/primitives.jsonl
  overhead: knowledge/runs/run-i2931-parent-cli-profile-baseline/overhead.json
  host_metrics: knowledge/runs/run-i2931-parent-cli-profile-baseline/host-metrics.jsonl
  repro: knowledge/runs/run-i2931-parent-cli-profile-baseline/repro.sh
parents: []
relations: []
papers: []
tags: [profiling, rust]
---

## 目的

親CLIのどこでCPU時間を使っているかを部品の単位まで測り、Rustへ置き換える部品を決める（#2931、親 #2903）。並行する5親でのp95を基準にした。

## 計測の方法

- driver: `tests/benchmarks/agents_ops/parent_profile.py`。`--checkout` の版を、linkedでないshared cloneに展開する。展開するのは `.agents/ops` と `src/utils` だけ。各プロセスは実際の `ops-code.lock` を共有で取り、実際のbare originと実際のflockを使う。`systemd-run`・`systemctl` はfakeで、呼出を記録して0を返す。
- GitHubはプロセス内のfake HTTP serverで、要求ごとに既存のfake-gh scenarioを実行する。scenarioの実行はlockで直列化し、注入する遅延（0・50・200 ms）はlockの外で待つ。GETにはETagを付け、`If-None-Match` には304を返す。TLSは使わない。
- 合成state: 親記録68件。計測用の親10件と、実ホストの分布を写した58件。合計28.19 MB、最大9.94 MB。同じ日に実ホストのregistryの件数とbytesだけを読み（68件、28.23 MB、最大9.96 MB）、規模を合わせた。実データはコピーしていない。
- 代表コマンド: `status`、`register`、`delegate`、`review-request`、`wait-worker`（`--timeout 0.5` の1周期で、終了コード124）、`merge-status`。並行Nでは、N個の親が同じコマンドを同時に起動する。各batchの前に、stateを同じseedへ戻す。
- 1プロセスのCPU時間は、`wait4` で得たuserとsystemの合計（子プロセスを含む）。部品ごとの内訳は metrics v2 の `components` で、main threadの排他的な区間ごとのCPU時間。`interpreter_startup` は入口の最初の文までのCPU時間、`unattributed` は残りのPython処理。
- 壁時計は、metricsの `process_elapsed_seconds`（プロセスの開始から終了まで）を使った。計測時のdriverは、起動順にプロセスを回収していた。そのため `summary-branch.json` の `wall_*` は、早く終わったプロセスで長めに出る（後で回収を直した）。mainの行はv1なので、mainとの比較には `elapsed_seconds` を使った。
- 「5親p95」の内訳には、c5・遅延50 ms・warmの各コマンド15プロセスのうち、CPU時間がp95にあたる1プロセスを使った。全プロセスの平均も記録し、p95の値とほぼ同じだった。
- cProfileは別のbatch（c5・遅延50 ms、各コマンド5プロセス）で取った。cProfileはCPU時間を1.2〜1.6倍に膨らませるので（同じ条件のp50の比）、割合だけを使う。builtinとcomprehensionの時間は、呼出元の部品へ按分した。
- Rustとの比較: 同じseedの68件について、Python（`json.loads` と実際の `unique_object` hook）と Rust（serde_json 1.0.149 の `Value` へ、重複keyを拒むVisitorでparse）で、全件の読込・decode・parse・複製・比較と、最大の記録のserializeを測った。それぞれ5回のうちの最小値で、プロセスのCPU時間。

## 結果

### 5親（c5・遅延50 ms・warm、各15プロセス）

| コマンド | CPU p50 / p95 (s) | 壁時計 p50 / p95 (s) | GitHub要求 p50 | registry索引の読込 p50 | registryの読込量 p50 | lock待ち p95 (s) | peak RSS p95 |
|---|---|---|---|---|---|---|---|
| status | 0.75 / 0.80 | 1.69 / 1.73 | 19 | 2 | 56 MB | 0 | 108 MiB |
| register | 5.67 / 6.14 | 30.15 / 31.62 | 17 | 48 | 1,354 MB | 24.93 | 177 MiB |
| delegate | 13.06 / 14.11 | 62.12 / 67.11 | 57 | 123 | 3,469 MB | 49.97 | 172 MiB |
| review-request | 10.70 / 11.28 | 49.86 / 52.88 | 44 | 99 | 2,792 MB | 39.18 | 172 MiB |
| wait-worker | 0.73 / 0.80 | 0.94 / 1.03 | 0 | 3 | 85 MB | 0 | 86 MiB |
| merge-status | 0.58 / 0.62 | 0.54 / 0.58 | 0 | 2 | 56 MB | 0 | 109 MiB |

エラーは全324プロセスで0件だった。

### 5親p95の部品別CPU時間

単位は秒、括弧内はプロセスのCPU時間に対する割合。

| 部品 | status | register | delegate | review-request | wait-worker | merge-status |
|---|---|---|---|---|---|---|
| registryの読込・parse・比較・複製・検証・保存 | 0.28 (38%) | 5.10 (85%) | 12.99 (93%) | 10.23 (93%) | 0.38 (52%) | 0.27 (48%) |
| GitHub応答の処理（decode・redact・cache_copy） | 0.00 (1%) | 0.01 (0%) | 0.02 (0%) | 0.01 (0%) | 0 | 0 |
| GitHub HTTP client | 0.02 (3%) | 0.05 (1%) | 0.08 (1%) | 0.06 (1%) | 0 | 0 |
| import | 0.21 (29%) | 0.20 (3%) | 0.20 (1%) | 0.21 (2%) | 0.26 (35%) | 0.22 (39%) |
| interpreterの起動 | 0.03 (5%) | 0.03 (0%) | 0.03 (0%) | 0.04 (0%) | 0.04 (6%) | 0.04 (6%) |
| 子プロセスの起動と待ち | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| その他のPython（unattributed） | 0.18 (24%) | 0.59 (10%) | 0.71 (5%) | 0.49 (4%) | 0.05 (6%) | 0.03 (6%) |
| 合計 | 0.74 | 5.98 | 14.04 | 11.04 | 0.73 | 0.57 |

delegateのregistryの内訳は、parse 7.71 s、ファイルの読込とdecode 4.11 s、読込の残り 0.51 s、比較 0.46 s、deepcopy 0.18 s。registerではdeepcopyが0.36 s。

cProfile（c5・遅延50 ms）の主な関数:

- delegate: 壁時計の75%が `flock` の待ち。CPUでは `json` の `raw_decode`（自身の時間が全体の最大）、UTF-8のdecode、`unique_object`（5プロセスで約880万回）とその集合内包。
- register: `copy.deepcopy` が5プロセスで約695万回。
- status: 壁時計の約50%がsocketの受信待ち。正規表現のcompileが約6%、`lstat` が5プロセスで約5.6万回。
- merge-status: JSONのparseが27%、importが19%、正規表現のcompileが17%（ほとんどimport中）。

### 条件による変化

CPU p95 / 壁時計 p95（秒）。

| コマンド | c1・50 ms | c5・0 ms | c5・50 ms | c5・200 ms | c10・50 ms | c5・50 ms・cold |
|---|---|---|---|---|---|---|
| status | 0.78 / 1.76 | 0.79 / 0.81 | 0.80 / 1.73 | 0.74 / 4.52 | 1.05 / 3.22 | 0.94 / 1.89 |
| register | 7.87 / 10.41 | 5.88 / 26.64 | 6.14 / 31.62 | 6.12 / 44.26 | 8.02 / 84.12 | 6.31 / 32.53 |
| delegate | 16.95 / 20.39 | 13.16 / 62.18 | 14.11 / 67.11 | 13.35 / 63.02 | 16.15 / 155.05 | 14.40 / 68.23 |
| review-request | 15.21 / 24.54 | 10.46 / 48.92 | 11.28 / 52.88 | 10.45 / 48.76 | 11.83 / 110.28 | 11.87 / 55.43 |
| wait-worker | 0.86 / 1.07 | 0.66 / 0.88 | 0.80 / 1.03 | 0.68 / 0.90 | 0.82 / 0.99 | 0.86 / 1.11 |
| merge-status | 0.75 / 0.82 | 0.60 / 0.57 | 0.62 / 0.58 | 0.57 / 0.54 | 0.71 / 0.70 | 0.83 / 0.81 |

c1・50 msとc10・50 msは、別のworkerのpytest（8並列）と重なった。batchの開始時のCPU PSI avg10が最大50%（c1）・34%（c10）、loadが最大約18で、CPU時間が1〜3割大きく出ている。他の条件では、PSI avg10は6%以下、loadは9以下だった。遅延0 msのc1（warm）のCPU p50は、status 0.67、register 5.69、delegate 12.50、review-request 10.30、wait-worker 0.59、merge-status 0.51 s。

c5のdelegateでは、`registry:ex` を62回取り、待ちが46.3 s、保持が12.35 s（p50）だった。1プロセスの例では、索引を124回、親記録を8,365回（3.47 GB、そのうち1,722回は256 KiB以上）読んだ。c5・0 msのregisterでは、`ownership:ex` の待ちが17.4 sで、他の親がそれぞれ約4.3 s保持していた。

registerのGitHub要求数は、c1では34、c5では5プロセス中4つが17だった。差は `GET issues/:n` の22回と5回で、原因は調べていない。

### mainとの比較

同じdriverで main（`6f80e1763`）を c1・c5・c10（遅延50 ms・warm）で測った。CPU p50 / 壁時計（`elapsed_seconds`）p50、秒。

| コマンド | main c5 | branch c5 | main c10 | branch c10 |
|---|---|---|---|---|
| status | 0.66 / 1.40 | 0.75 / 1.42 | 0.75 / 1.48 | 1.03 / 2.19 |
| register | 5.46 / 28.98 | 5.67 / 29.89 | 5.34 / 56.10 | 7.67 / 81.30 |
| delegate | 12.89 / 62.06 | 13.06 / 61.86 | 12.60 / 118.75 | 16.03 / 153.80 |
| review-request | 10.08 / 47.16 | 10.70 / 49.55 | 10.50 / 96.63 | 11.63 / 109.39 |
| wait-worker | 0.55 / 0.60 | 0.73 / 0.62 | 0.72 / 0.64 | 0.80 / 0.65 |
| merge-status | 0.48 / 0.25 | 0.58 / 0.27 | 0.63 / 0.34 | 0.69 / 0.34 |

GitHub要求数はすべて同じだった。branchのc10は他のworkerの負荷と重なり、mainのc10は重ならなかった（mainの計測中のbatch開始時のCPU PSI avg10は1.3%以下）。c5の差は、v2の計測の負荷（次の節）とホストの負荷を合わせたもの。

### 計測の負荷

静かなホスト（load 1.3〜1.8、CPU PSI avg10 0.8%以下）で、mainとbranch（`bca80dcc3`）を交互に2回ずつ測った。c1・遅延0 ms・warmで、計測ありが各12プロセス、計測なしが各10プロセス。CPU p50（秒）。

| コマンド | main 計測なし | main 計測あり（v1） | branch 計測なし | branch 計測あり（v2） |
|---|---|---|---|---|
| status | 0.563 | 0.572 | 0.567 | 0.634 |
| merge-status | 0.435 | 0.431 | 0.437 | 0.513 |
| wait-worker | 0.495 | 0.496 | 0.495 | 0.571 |

- 計測なしでは、branchとmainの差は0.005 s以下だった。
- v2の計測は、短いコマンドに0.07〜0.08 sを足す（v1はほぼ0）。そのうち約0.06 sは `urllib3.util.url` のmodule本体（正規表現のcompile）で、計測なしの約5 msが約20〜60 msに延びる。`builtins.__import__` のhook（`_timed_import`）を外すと消える。深さだけを数える単純なwrapperでは起きない。`_Section`・`_attach`・`hasattr` の検査を1つずつ外しても残った。仕組みは特定できていない。
- この時間はimportの区間に入る。そのため、読取系のimportの割合（29〜39%）は、約0.06 s分多めに出ている。

### 実ホスト（読取専用のコマンド）

同じ日に、実ホストで `status` と `merge-status` を3回ずつ、`PARENT_METRICS_FILE` を付けて実行した。HEADは `bca80dcc3`、linked worktreeから、親 #2903 に対して実行した。実行の前に、2つのコマンドがstateを書き換えないことをコードで確かめた。小さなbenchでも、実行の前後でstate以下の全94ファイル（大きさ・mode・mtime・SHA-256）が変わらないことを確かめた。実行中のloadは1.6〜1.9、CPU PSIのavg10は0.01〜1.4%だった。

| コマンド | CPU (s) | 壁時計 (s) | registry | import | GitHub client | その他のPython | GitHub要求 | GitHubの待ち (s) |
|---|---|---|---|---|---|---|---|---|
| status | 1.86〜1.91 | 13.8〜15.0 | 0.31〜0.33 | 0.19〜0.23 | 0.26〜0.27 | 1.07〜1.10 | 30（304は0） | 11.8〜13.1 |
| merge-status | 0.53〜0.55 | 0.54〜0.55 | 0.31 | 0.15〜0.16 | 0 | 0.05 | 0 | 0 |

- どちらも、registryを2回全件読んだ（記録136回、56.6 MB、そのうち28回は256 KiB以上）。
- 実際の親のstatusでは、その他のPythonが1.1 s（CPUの57%）で、合成benchの0.18 sより大きい。cProfile（1回、CPUを約2.3倍に膨らませる）での主な内訳は次のとおり。
  - コメントの記録（`parent/comment_journal.py`）の `entries()` が22回呼ばれ、そのたびに同じ記録を読み直す。合計で約1.1万回ファイルを開く。
  - decision logの描画（`decision_logs/projection.render` 191回）の中で、`worker_logs/safety.check` が約4.2万回、再帰的に文字列を調べる。
  - `issues/transport.redact` が文字列ごとに環境変数を読み、`os.environ.get` が約13万回になる。
  - decision logの検証（`decision_logs/schema.validate_record`）で、`copy.deepcopy` が約27万回。
- statusの壁時計の約85%はGitHubの待ち（30要求、TLSあり）。304の応答は0件だった。

### registryの基本操作: PythonとRust

同じseedの68件（28.19 MB）について、5回のうちの最小のCPU時間（秒）。

| 操作 | Python | Rust | 比 |
|---|---|---|---|
| 全件のファイル読込 | 0.0042 | 0.0039 | 1.1 |
| 全件のUTF-8 decode | 0.0220 | 0.0130 | 1.7 |
| 全件のparse（重複keyの検査あり） | 0.0531 | 0.0337 | 1.6 |
| 全件のparse（検査なし、Pythonのみ） | 0.0412 | — | — |
| 全件の複製（deepcopy・clone） | 0.0308 | 0.0055 | 5.6 |
| 全件の比較 | 0.0008 | 0.0029 | 0.3 |
| 最大の記録のserialize（indent 2・sorted keys） | 0.0178 | 0.0090 | 2.0 |

Pythonの `json` はC実装なので、同じ処理をRustにしても、parseとdecodeは1.6〜1.7倍しか速くならない。`unique_object` hookはparseを約1.3倍遅くしている。Pythonの比較が速いのは、deepcopyした側が元の文字列を共有するため。実際のCLIは別々にparseした2つを比べ、1回約0.004 s（delegateで0.46 s / 約123回）かかっている。

## 考察 / Findings

### 観察

- 書込み系（register・delegate・review-request）では、CPU時間の85〜93%がregistryの読込・parse・比較・複製だった。delegateは1回の実行で28 MBのregistryを約123回読み直し、3.47 GBを読む。
- 読み直しの回数は、GitHubへの要求の数で決まる。`parent/github.py` の `io_scope()` は、要求ごとに `Store.unlocked_read()` に入る。`unlocked_read()` は、lockを手放す前と取り直した後に `read_data()` で全記録を読み、全体を比べる。どちらの読込も `registry:ex` を持ったまま行う。費用は「要求数 × stateの大きさ」に比例する。
- 1回の全件読込とparseは、Pythonで約0.08 s（読込・decode・hook付きparse）。delegateの12.99 sは、その約123回分と比較・複製でほぼ説明できる。
- 5親の壁時計は、CPU時間の4〜5倍だった。待ちのほとんどはlock待ちで、他の親が `registry:ex` を持ってCPUを使っている時間。遅延を0・50・200 msと変えても、delegateの壁時計は62・67・63 sでほとんど変わらなかった。10親では、delegateの壁時計p95が155 sになった。
- 読取系（status・merge-status・wait-worker）はCPU 0.6〜0.8 s。registry（全件を2〜3回読む）が38〜52%、importと起動が34〜45%だった。opsの `__pycache__` がないと、importが約0.22 sから約0.40 sに増えた。
- 実ホストのstatusでは、registryは0.31 s（17%）で、その他のPythonが1.1 s（57%）だった。同じコメントの記録の読み直し、decision logの描画と検査、redactでの環境変数の読込など、同じ処理の繰返しが多い。合成benchの親は小さいので、この部分を小さく見積もっていた。

### 仮説

- registryの読み方を直せば、書込み系のCPU時間は6〜13分の1になる。変化の検出をfile単位のfingerprint（device・inode・size・mtimeとcontentのhash）に替え、要求ごとの全件読込と全体の比較をやめる、という直し方を想定した。lockの保持もCPU時間とともに縮むので、5親の壁時計は、自分のCPU時間・GitHubの待ち・他の親の短い保持の合計（数秒）になるはず。この見込みはまだ測っていない。
- 上の改善のほとんどは読み方を直すことによるもので、言語によるものではない。同じ読み方をPythonで実装した場合と比べると、Rustで減るのは1コマンド約0.07 s（全件の読込を1回と、最大の記録の保存を1回と仮定）。Rustの利点が大きくなるのは、stateが今より大きくなった場合と、Rustの入口がPythonの起動とimportを通らない場合。

## Rust化の提案

Rust版は読み方の問題も直すことを前提にした。CPU割合は、5親（c5・遅延50 ms・warm）のp95のプロセス。

| 部品 | 5親p95でのCPU割合 | 判断 | 理由 |
|---|---|---|---|
| registry store（読込・重複keyの検査・変化の検出・snapshot・保存） | 書込み系85〜93%、読取系38〜52% | Rust化する（第一候補） | CPUの大半で、lockの保持時間の大半でもある。並行時の壁時計を決めている |
| GitHub応答の処理（decode・redact・cache_copy） | 0〜1% | Rust化しない | 小さい |
| GitHub HTTP client のCPU | 1〜3% | Rust化しない | 小さい |
| GitHubの待ち | CPUではない | 対象外 | 外部の遅延。要求の数を減らして直す（#2891） |
| lockの待ち | CPUではない | 直接は対象外 | 原因はregistryのCPU。registry storeを直すと縮む |
| import・interpreterの起動 | 読取系34〜45%、書込み系1〜4% | 部品のRust化では減らない | Pythonの入口を通る限り残る。launcher `tl` と、版を作るときのbytecodeの事前生成で扱う |
| その他のPython（unattributed） | 4〜24% | Rust化しない | 合成benchでは1か所に集中していない |
| 実ホストのstatusのその他のPython（コメントの記録・decision logの描画と検査・redact） | 実ホストのstatusで57%（合成benchにはほぼない） | Rust化しない。先にPythonで回数を減らす | 同じものを繰り返し読む・調べる処理で、問題は言語ではなく回数 |

registry storeに求めるもの:

- 要求ごとの全件読込をやめる。lockを手放す前と取り直した後の比較は、file単位のfingerprintで行う。
- 読込は索引と対象の記録だけにする（遅延読込）。Python側に返すのも、コマンドが使う記録だけにする。全記録をPythonの辞書として受け取ると、Python側のparseが残る。
- 重複keyの検査はparserの中で行う（Pythonの `object_pairs_hook` を通さない）。
- deepcopyで保存前の状態を残して差分を取る方法をやめ、変更した記録だけをserializeする。

見込み（5親p95のCPU時間、秒）。registry以外は今の値のまま、registryはRustで全件の読込を1回と最大の記録の保存を1回（約0.06 s）とした。

| コマンド | 今 | 見込み | 倍率 | 読み方だけ直したPython版（約0.13 s） |
|---|---|---|---|---|
| status | 0.74 | 0.51 | 1.4 | 0.58 |
| register | 5.98 | 0.93 | 6.4 | 1.00 |
| delegate | 14.04 | 1.11 | 12.6 | 1.18 |
| review-request | 11.04 | 0.88 | 12.6 | 0.94 |
| wait-worker | 0.73 | 0.41 | 1.8 | 0.48 |
| merge-status | 0.57 | 0.35 | 1.6 | 0.42 |

読取系で残るCPU時間の大半（0.25〜0.30 s。計測の負荷の約0.06 sを含む）はimportと起動。読取系を速くするには、registry storeより、launcherとbytecodeの事前生成が効く。実際の親のstatusでは、その他のPython（約1.1 s）を先に減らす必要がある。

## summary.mdとの関係

`parent_cli` はこのノードで新しく登録したtaskで、summary.mdにはまだ節がない。summary.mdは文字数の上限（20,000字）に達しているため、このノードでは節を足していない（`summary_impact: none`）。節の追加と、そのための整理は担当親に任せた。

## 制約と未確認事項

- benchの親は小さい（子issue・PR・worker・commentの数が少ない）。実ホストのstatusでは、GitHub要求が30（benchは19）、その他のPythonが1.1 s（benchは0.18 s）だった。書込み系も、実際の親ではその他のPythonが大きい可能性がある。
- fake GitHubはTLSを使わず、scenarioの実行も直列。HTTP clientのCPUは実際より小さい。
- 「cold」で消したのはopsの `__pycache__` だけ。標準libraryとsite-packagesのbytecodeは残した。
- `/proc/self/stat` の起動時刻は10 ms単位。
- 計測した版（`de541b2b6`）の後に、rate limitをendpoint別に記録する項目と、guardの後でmetricsをimportする変更を足した。表の値は、この2つの前の版のもの。
- 見込みの表は、registryのRust化で `unattributed` が変わらないと仮定した。読み方を直した版で、壁時計とあわせて測り直す必要がある。
- v2の計測を有効にすると、短いコマンドで約0.07 s増える（計測の負荷の節）。仕組みは特定できていない。
- registerのGitHub要求数がc1とc5で違う理由は調べていない。

## 再現

`repro.sh` に、Baseline・mainとの比較・計測の負荷の比較・基本操作の比較のコマンドを置いた。RustのsourceはGitHubの #2931 の結果コメントに載せた（knowledgeのrunには `.rs` を置けない）。
