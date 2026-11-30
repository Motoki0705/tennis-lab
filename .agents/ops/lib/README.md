# Headless agent共通ランナー

`agent_exec.sh` はこのcheckoutの `.venv/bin/python` で `agent_runtime.py` を実行する。
Linux（`/proc`、flock、child subreaper）を前提に、Claude/Codexの1ターンを実行・保存する。
担当registry、実行枠、GitHub操作、タスクの合否判定は呼出元が管理する。
親文脈のあるruntime結果・欠測と後続の親判断は [判断記録](../decision_logs/README.ja.md#捕捉元と未対応入口)で辿る。
記録対象外のrunnerも同節に明記する。

| ファイル | 責務 |
|---|---|
| `identity.py` | parent・board・Herdr表示・レビューが共有する環境由来のroot session識別。IDの引数指定や推測をせず、混在と子agentを拒否する |
| `codex_queue.py` | boardとcodex-scheduled-followupが共有するqueue投入と実行証拠の照合。timerや担当操作は持たない |
| `agents.conf` | 役割の既定値・用途別の固定プロファイル |
| `agent_settings.py` | 設定の検証・優先順位・実CLIの引数構築 |
| `agent_events.py` | 構造化イベントの検証と実効値・使用量の抽出 |
| `agent_output.py` | 出力JSON Schemaの固定と構造化結果の検証 |
| `agy_headless.py` | issue補足追加と引用読解用agyの読み取り専用1回実行。profileの固定版・logのモデル・構造化結果を照合 |
| `agy_permissions.py` | コマンド・引数・フラグの定義から、両端を固定したagyの権限規則を生成 |
| `agy_hook.py` | 使い捨てworkspaceのPreToolUse設定と、controller側で動く拒否・記録処理 |
| `agy_capture.py` | 本番と調査ハーネスで共有するstreamのコマンド捕捉・正規化・集計 |
| `agent_runtime.py` / `agent_runtime_impl.py` | checkoutを保護する薄い入口 / run/session対応、同一sessionの排他・継続・停止、ローカル記録 |
| `opsproc.py` | 外部コマンド、プロセス識別・グループ停止・離脱した子孫の回収 |

固定commitとGitHub GETの取得・隔離CPUテストは [review_tools](review_tools/README.md) を正本とする。

## ナレッジ記録専用PRのCI

`PYTHONPATH=.agents/ops` で [`lib.knowledge_ci`](knowledge_ci.py) を利用できる。
`classify_pr(root: Path, *, head_sha: str, base_sha: str, merge_sha: str) -> Scope` に
PRのHEAD、現在のマージ先、GitHubのテスト用マージコミット（`refs/pull/<number>/merge`）の完全SHAを渡す。
全履歴の取得済みリポジトリで、両親を照合し、分岐点からHEADまでとマージ先からテスト用マージコミットまでの
全差分を調べる。renameの両端と削除を含む。`Scope.records_only` と `Scope.reason` を返し、範囲外の変更や
比較を確定できない場合は理由付きで通常CIを選ぶ。対象は `knowledge/nodes/`、`runs/`、`Papers/`、
`citation_map/`、`reports/` の通常ファイルと `knowledge/summary.md`。`.sequence` とrun同梱の再現スクリプトも含む。

記録専用の `pull_request` では、`Knowledge library` の `knowledge` がテスト用マージコミットを検査する。
`kg_validate.py --check-summary --base-ref <base_sha>` は構造・連番・履歴・保存規則を、`kg_repro_paths.py` は
再現パスの参照を調べる。通常のPRはCPU結果を `Python` に集約し、`main` へのpushは通常のCPUテストと変更に応じた
ナレッジ検査を実行する。

照合には以下を使う。

1. 対象リポジトリの `GET /repos/{repo}/actions/workflows/knowledge.yml/runs` を `event=pull_request` と `head_sha` で絞る。
2. 対象runの `GET /repos/{repo}/actions/runs/{id}/artifacts` から、その最新attemptの
   `artifact_name(run_id: int, run_attempt: int) -> str`（`knowledge-records-<run>-<attempt>`）に一致する
   有効なartifactを一意に選び、`knowledge-records.json` を取得する。
3. `verify_result(data: bytes | None, run: Mapping[str, object], *, pr_number: int, head_sha: str, base_sha: str, merge_sha: str) -> None`
   に結果ファイルのバイト列、REST APIのrunオブジェクト、現在のPR番号・HEAD・マージ先SHAを渡す。
   `merge_sha` には `classify_pr` で使ったテスト用マージSHAを指定する。runと個々の検査の成功、
   PR番号、HEAD、比較元、テスト用マージSHA、run ID、attemptを照合する。`ValueError` は拒否理由を示す。

JSONの `schema_version` は `1`。`scope` は `records-only`。識別情報は `pr_number`、`head_sha`、`base_sha`、
`merge_sha`、`run_id`、`run_attempt`。`checks` に `kg_validate` と `kg_repro_paths` のstep outcomeを、
`conclusion` に両方が成功した場合は `success`、それ以外は `failure` を記録する。比較元が進んだ場合も、
成果物が示す比較元とテスト用マージで照合し、その比較元が `main` の祖先なら結果を使う。GitHubのrerunは元イベントのSHAを利用する。
[GitHub Actionsの再実行](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/re-run-workflows-and-jobs)

## メインcheckoutと運用jobの排他

`checkout_lock.py` はGit共通ディレクトリの `ops-code.lock` を共有する。
有限の運用jobは `.agents/ops/checkout_job.py --repo <main> -- <command...>` で起動し、
コードのimport前から終了まで共有lockを保持する。exec後もFDを継承するため、子が継承したFDを
閉じるまで排他が続く。systemdのcleanup・report・triage・dispatch判定はこの入口を使う。
手動で同じ運用jobを実行するときもこの入口を使う。lockファイルは削除しない。
systemdの失敗通知用oneshotはlauncherの失敗も報告するため、通知モジュールを直接起動する。

### 既存CLIと新規jobの接続

有限jobの公開入口はlauncherの外から呼ぶと75で拒否する。launcherはexec前にlock FDと
repo rootを子へ渡し、入口の `require_checkout_job()` が実FDのinode・共有lock・中断マーカーを
検査する。環境変数を設定するだけでは通らない。手動実行とsystemdの起動方法は同じ。

| 入口 | 起動方法 |
|---|---|
| `ops-report/ops_report.py` の全subcommand | 有限launcher。直接file実行は拒否 |
| `cleanup/cleanup.py` のscan/apply-auto/delete | 有限launcher。直接file実行は拒否 |
| `worktree_cleanup` のscan/cleanup（dry-run含む） | 有限launcher。直接module実行は拒否 |
| `storage_tier` の全subcommand（dry-run含む） | 有限launcher。直接module実行は拒否 |
| `shared_memory/autodream_job.py run`（dry-run含む） | 有限launcher。直接file実行は拒否。[AutoDream](../shared_memory/README.md#autodream) |
| `dispatcher run` / `dispatcher.judgement` | 有限launcher。直接の判定起動は拒否 |
| `dispatcher supervise` | `--supervisor` 専用launcher。直接CLIや有限launcherからは拒否 |
| `board web` | `--board-web-port PORT` 専用launcher。直接CLIからは拒否 |
| dispatcherのinit/status/enable/disable/shutdown等、boardの投稿・状態CLI | 判定agentや常駐jobを起動しない管理入口。直接利用可能 |

新しい有限jobはCLIのproject importより前に次を置き、serviceと手動例を
上の有限launcherへ接続する。CLIを呼ばない内部Python APIのテストは、必要な依存を直接渡してよい。

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # .agents/ops
if __name__ == "__main__":
    from lib.checkout_lock import require_checkout_job
    require_checkout_job()
# project imports and main follow
```

```bash
.venv/bin/python .agents/ops/checkout_job.py --repo "$PWD" -- \
  .venv/bin/python .agents/ops/<job>/<entry>.py <arguments...>
```

別の有限CLIをsubprocessで呼ぶ場合もlauncherを使う。Pythonのsubprocessは既定でFDを閉じるため、
環境変数だけを引き継いでも入口は拒否する。内部APIを呼ぶ場合は、呼出元jobのlock保持中に実行する。

`--supervisor` の試験用state overrideはlauncherの `--state-dir` / `--parent-state-dir`、
`--once` は `--` の後へ渡す。常駐入口は共有lockを寿命全体で保持しないため専用modeを使う。

常駐dispatcherは `checkout_job.py --repo <main> --supervisor` でimportを保護し、各周期の
reconcile/assign/launchでは設定したjob checkoutと実行コードのGit共通lockを共有で取る。
どちらかが更新中・復旧待ちなら周期を見送る。寿命全体では保持しない。
`ops-control.lock` はspinによるdispatcherのON/OFFと保守時の停止・再開を直列化する。
保守側は両lockを非待機で取得し、jobや制御操作と競合したら延期する。
board webは `checkout_job.py --repo <main> --board-web-port 8790` でimportを保護し、
HTTP requestごとにも非待機の共有lockを取る。更新中のrequestは503で再試行を求め、
registry待ちのHTTP workerがwebの保守終了を塞がない。保守側が停止・再開する。
常駐serviceに共有lockを寿命全体で保持させない。

state rootは `${XDG_STATE_HOME:-~/.local/state}/tennis-lab-agents`。
共通lockはstate rootを変更しても変わらず、同じGit共通ディレクトリへ集約される。

更新中は同じGit共通ディレクトリの `ops-code.blocked` も保持する。更新processが失われても
launcherはマーカーが残る間、コードをimportせず75で拒否し、supervisorも新規処理を始めない。
マーカーを手動で消さず、mainの追跡ファイルとGit操作を修復してからgit-syncを再実行する。
更新側が整合性を確認してマーカーを解除する。

`opsproc.run_process_group()` の任意引数 `cancel` は `threading.Event`。
set済みなら起動せず、実行中のsetはprocess groupを停止・回収して `ProcessCancelled(CommandError)`
を送出する。timeout・通常終了の回収と、cancelを指定しない既存呼出の動作は保持する。
呼出元はrequest取消・service停止のEventを接続し、後段commitとの同期を別途行う。

### 対話CLIの保護

次の対話CLI入口は、stdlibによるpath設定と `checkout_lock.run_cli()` の呼出だけを行う。
`run_cli()` は共有lockを取った後に本体moduleをimportする。共有lockはメインcheckoutのコードを使う区間を保護する。
Pythonは入口全体をlock取得前にcompileするため、入口へ実処理・project importを置かない。
**起動方法は従来どおりで、launcherの追加は不要**。
同じ入口の短いstatus/help操作も保護する。subcommandの選別と入口の取りこぼしを避け、
Gitメタデータの読取とlock操作に留めるための判断である。

| 入口 | lock取得後の本体 | 保持する期間・用途 |
|---|---|---|
| `python -m parent wait-worker` / `parent.cli` の同サブコマンド | `parent.worker_wait` | runner・CI・queue・local job・空き枠の観測間隔（最大1秒）は解放。runの照合と同期runner statusは保持。statusの上限は60秒と `--timeout` の残り時間の短い方 |
| `python -m parent wait-supplement` / `parent.cli` の同サブコマンド | `parent.supplement` | `gh run watch` の実行中は解放。開始前のrun特定と終了後のissue照会は保持 |
| 親CLIの `wait-merge` と `review-request`・`merge-knowledge`・`merge-confirm`・`merge-continue` の `--wait` | `lib.ops_review.merge_gate_impl` | 進行イベントの観測間隔（0.25秒）は解放。保存状態の読取は保持 |
| `python -m parent` / `python -m parent.cli` のその他の操作 | `parent.cli_impl` | 起動、公開、復旧などは終了まで保持。`board` / `display` は委譲先のCLIの終了まで保持し、起動時の共通引数の解析は操作名より前だけに限る（`passthrough_commands`）。通常の `run-worker` は活動中のrunnerとの契約・結果の照合と回収を保護する。手動workerの修正は次の `merge_gate.py` と同じ上限。`improvement-expire` は有限launcherも必須 |
| `python -m parent.worker_monitor` | `parent.worker_monitor` | 専用のdetached worktreeを起動元に要求し、照合してからclaimする。CI・queue・local job・空き枠の観測ではレジストリ処理の区間だけ共有lockを保持 |
| `review/merge_gate.py` | `lib.ops_review.merge_gate_impl` | [通常起動は専用worktree](../review/README.md#実行と保存)。メインcheckoutから直接起動した場合は判定・merge・公開と活動中のrunnerを保護し、PR CI・依存・修正結果・rate limitの観測間隔で解放する。正式レビューは `--agent-timeout`（既定1800秒）と回収で区切る。手動workerの修正はrunner内部1800秒、同期終了待ち1810秒、終了要求8秒と強制停止の回収2秒で区切る。強制停止時は保存済みの起動記録から終了証拠を照合する |
| `lib/agent_exec.sh` / `lib/agent_runtime.py` | `lib.agent_runtime_impl` | 実行中のrunner契約、出力解析、回収を保護し、runnerの終了まで保持。`--timeout` 指定時はその実行時間と終了回収で区切る |
| `python -m explain_html` | `explain_html.cli_impl` | リクエスト・生成・公開を一貫した版で扱うため、メイン由来の `serve` は待受中も保持。起動時の初期化から3600秒で終了を要求し、終了処理を含め3615秒でプロセスを打ち切る。背景serveも自身で取得し、同じ上限を使う |
| `python -m ci_watch` | `ci_watch.cli` | GitHubのページ取得・複数対象の収集が終わるまで |
| `python -m project_progress` | `project_progress.cli_impl` | 同上 |
| `python -m shared_memory` / `python -m shared_memory.cli` | `shared_memory.cli_impl` | 共有memoryの検査・公開・マージが終わるまで |
| `python -m issue_supplement` | `issue_supplement.cli` | 生成・検証・取得serverを含む全体 |
| `python -m lib.ops_review.evaluation` | `lib.ops_review.evaluation.cli_impl` | 比較・検証の全体 |
| `python -m lib.review_tools.mcp_server` / `python -m lib.review_tools.review_server` | `lib.review_tools.mcp_server_impl` / `lib.review_tools.review_server_impl` | stdio取得serverは同じツール契約でセッションを提供する間保持。stdinの終了または呼出元runnerの回収で解放 |
| `python -m opsreport.mcp_server` / `python -m opsreport.reproduction_server` | `opsreport.mcp_server_impl` / `opsreport.reproduction_server_impl` | stdio取得・CPU検証serverは同じツール契約でセッションを提供する間保持。stdinの終了または呼出元runnerの回収で解放 |
| `dispatcher/worker.py` | `dispatcher.worker_impl` | 予約と活動中のrunnerの契約を終了記録まで照合するため、runnerの実行・回収の間保持 |

lockの対象は `checkout_lock.py` 自身の実体が属するcheckoutで決める。cwd、`--repo`、
state先で別checkoutのlockを取らない。linked worktree由来のコードには寿命lockを取らない。
内部APIのimportも新たな寿命lockを取らない。registry transactionの保護は次節のとおり。
入口のbootstrapは自身の `.git` / gitdir / commondirを直接読み、外部commandを起動しない。
separate git-dirのメインも保護し、壊れたメタデータは75で拒否する。
共通Git照会も `GIT_DIR` / `GIT_COMMON_DIR` / `GIT_WORK_TREE` の継承値を除外する。

更新側が排他lockを持っていれば、待機をstderrへ出し、**更新完了を待ってからproject importを始める**。
取得・repoの識別に失敗した場合や、取得後にも中断マーカーが残る場合は、理由を出して75で拒否する。
表の外部待機では、`checkout_wait()` が共有lock下でsource checkoutの完全HEADを読み、自身の共有FDを閉じる。
待機中はsleepや外部コマンドの完了待ちだけを行う。復帰時は共有lockを取り直し、Gitディレクトリ・中断マーカー・
HEADを照合してから処理を続ける。HEADが変わった場合は旧・新HEADと再実行の案内をstderrへ出して75で終了する。
Gitの版照会はこの待機の境界で行い、最初のbootstrapはGitメタデータの直接読取だけでlockを取る。
マージ進行controllerの中断通知と再開手順は [マージ自動進行](../review/README.md#実行と保存) を参照。
通常の共有lockのFDはexecで閉じ、Pythonのfork子でも閉じるため、
外部Codex/Claude・toolだけが存続しても親CLIのlockを保持しない。ただしメインのコードを使う
子のrunner/serverは上表の自身の入口で独立に保持する。有限launcherの既存FD継承契約とは区別する。

`agent_exec.sh` は短いbootstrap全体を1つのcompound commandとしてbashに先にparseさせ、
Pythonへexecする。Pythonがlock待機している間にbashがscriptの続きを読み直すことはない。

boardの投稿/status、worker_status、herdr_labels、issuesの短い管理CLIとhookは寿命lockの対象外。
常駐dispatcher/board webは周期lockと保守停止を使い、寿命全体では保持しない。
`src/` の学習・評価、training queue workerはこの保護の対象外。

延期時はkernelの `/proc/locks` と `/proc/<PID>/cmdline` から実際の保持者を取得し、
`lock_holders`（`entry`・`pid`・read/writeの`mode`、判別できるときは `parent_issue`）をgit-syncのstatus/journalに記録する。
任意の引数・promptは記録しない。PIDファイルは作らず、異常終了後の古い記録で延期しない。
取得中に終了したPIDは除き、権限不足等の詳細取得失敗は `inspection_error` として明示する。

### registryと保守呼出のlock順

レビューの本体は `.agents/ops/review/` に置く。内部APIと評価入口は、同じソースを指すリポジトリ内の symlink から `lib.ops_review` として import し、他の `review` パッケージとの衝突を避ける。
他モデルの同名 `review` package/namespaceが先に読み込まれていても、それを置換しない。

parent/dispatcherの `Store.locked()` / `consistent_snapshot()` とworktree expiryのjournal回復は、必ず
**checkout → registry** の順に取得する。所有者変更・board送信の `Store.ownership()` を使う経路は、
**checkout → ownership → registry** とし、ownershipを保持してcheckoutを待たない。
直接Python APIやworktreeからの呼出も、transaction中は
sourceのGit共通ディレクトリの共有lockを取る。保存済みjobがメイン由来のrunnerを参照する場合も、
registryを持ったままrunnerのcheckout待ちに入らないためである。registryを一時解放するI/O中も
checkoutは保持し、再取得の順序を変えない。更新が先ならregistry取得前に理由を出して待つ。
registry transactionを終了してからrunnerを待つ経路では、次のtransactionで改めて
checkoutから取得する。runner待機・GitHub通信をregistryの保持下へ戻さない。
`consistent_snapshot()` はregistryを共有読取後に、自分で追加したcheckout lockを検証後に解放する。
呼出元のGitHub I/Oでregistryを保持せず、入口のlockは上表の外部待機区間で解放する。

dispatcherの `__main__.py` / `cli.py` / `dispatch.py` も薄いbootstrapで、
`dispatcher.cli_impl` のimport前に保護する。runは有限launcher、superviseは専用launcherという
既存契約を維持する。git-syncの `__main__.py` / `sync.py` は本体と依存のimportだけを共有lock下で
行い、自身の排他lock取得前にその共有lockを解放する。本体には遅延project importを置かない。
復旧主体のgit-syncだけは残存マーカーがあっても起動し、既存のpreflightでcheckoutを検証して回復する。

更新側の `Maintenance.pause()` → dispatcher statusと、`Runtime.inspect()` →
runner status/stopだけは、親の実FDを `pass_fds` と専用contextで同期子へ明示的に渡す。
入口はGit共通ディレクトリ・FDのinodeと `/proc/self/fdinfo` の実flockを照合する。
排他contextはstatus/stopに限定し、flockを取り直さないため更新側の排他を共有へ降格しない。
これにより更新中も保守照会・停止が完了する。通常の直接CLIは更新完了を待つ。
contextの環境変数は入口で消費し、継承FDは再exec不可・fork時closeに戻す。
status/stopを中継するwrapperもFDを明示的に継承する。環境変数だけの中継は実FD検証で拒否する。
外部agentのrun/resume・worker起動には渡さず、親CLIの終了後に不当に更新を止めない。

## agyの共通呼び出し部品

`agy_headless.py` は `agent_exec.sh` とは独立した、issue補足追加と引用読解用の同期Python API。
導入・ログイン・更新・手動疎通は [runner README](../../../scripts/github_actions/README.md#agyの導入と疎通) にある。
`sys.path` にこの `lib/` を加え、次の公開APIを使う。`jsonschema` が必要で、schemaの方言と
外部参照の拒否は既存の `OutputSchema` に従う。

```python
from pathlib import Path
from agy_headless import DEFAULT_AGY, AgyError, AgyResult, run_headless

try:
    result: AgyResult = run_headless(
        agy=DEFAULT_AGY,
        cwd=Path("/private/disposable-checkout"),
        prompt_file=Path("writer-prompt.md"),
        json_schema=Path("writer.schema.json"),
        log_file=Path("/private/run/writer.log"),
        timeout=600,
    )
except AgyError as error:
    reason = error.reason
    denied_actions = error.denied_actions
else:
    supplements = result.structured_output
```

`run_headless(*, agy: Path, cwd: Path, prompt_file: Path, json_schema: Path,
log_file: Path, timeout: float = DEFAULT_TIMEOUT, model: str | None = None,
config_file: Path = DEFAULT_CONFIG, profile: str = "issue_supplement") -> AgyResult` が公開する呼び出し契約。
相対パスは呼出元のcwdを基準に解決する。prompt/schemaはUTF-8ファイル。
`cwd` は呼出元が用意し片付ける使い捨てworkspace、`log_file` はその外側の非公開領域を必須とする。
controller checkout内で直接呼び出さず、smokeもテンプレートのコピーを使い捨てworkspaceへ置く。
schemaの原文をprivateな一時ファイルへ固定し、同じ内容でCLIとローカル検証を行う。
promptはUTF-8で96 KiB以内なら `-p`、それを超える場合は `--input-format stream-json` の
単一userイベントを0600の一時ファイルからstdinへ渡す。workspaceの外で扱い、内容の省略・分割はしない。
長い固定入力・verifier入力・修正入力でもLinuxの単一引数上限へ達しないよう、byte数で経路を決める。
`timeout` の既定は600秒。有限の正数で、実行前後の `--version` とheadless呼び出し全体の上限秒数。
timeoutでは既存の `opsproc.run_process_group` がCLIと同じprocess groupのtoolを回収する。

- `load_config(config_file: Path = DEFAULT_CONFIG) -> AgyConfig` は `agents.conf` の4キーだけを設定元とする。
  `AgyConfig` は `version: str`, `url: str`, `sha256: str`, `model: str` を持つfrozen dataclass。
  `DEFAULT_CONFIG` はこのモジュールの隣の設定ファイル。環境変数の同名キーは読まない。
  4キーは `AGY_VERSION`, `AGY_URL`, `AGY_SHA256`, `ISSUE_SUPPLEMENT_AGY_MODEL`。
  導入テスト用の明示configでは `file://` のtarballも使える。通常は公式GitHub Releaseの版付きasset URLと
  release APIが返したSHA-256 digestを固定する。
  引用読解は `profile="citation"` を明示し、`CITATION_AGY_VERSION` / `CITATION_AGY_URL` /
  `CITATION_AGY_SHA256` / `CITATION_AGY_MODEL` の別pinを使う。`load_config(..., profile="citation")`
  でも同じ設定を取得する。実行APIのmodel引数は選んだprofileのpinと一致する値だけを許可する。
  citationは1.5.9 / `gemini-4-hydrogen-high`、issue_supplementの既定は従来の1.4.11 /
  `gemini-3.8-flash-high`。モデルの実効log labelもprofileごとに照合し、別モデルへfallbackしない。
  `DEFAULT_AGY` のCI用パスは維持する。ローカル呼出側は `agy=Path.home() / ".local/bin/agy"`
  を渡す。共有の読み取り権限・user settings guard・JSON検証は同じものを使う。
- `model` の省略時は `ISSUE_SUPPLEMENT_AGY_MODEL` を使い、明示しても固定値と異なれば起動前に拒否する。
  `AGY_CLI_DISABLE_AUTO_UPDATE=true` を子環境へ設定し、実行前後の版が `AGY_VERSION` と一致することを確かめる。
  logの選択モデル表示は、既知のslugに対応するlabelと全件一致しなければ拒否する。
  新しいモデルを採用するときは設定と `MODEL_LABELS` の対応を一緒に更新する。
- `readonly_settings() -> dict[str, Any]` が生成する固定modeと `permissions` を
  `<log_file>.settings.json` へ呼び出しごとに排他的に書き、`--settings` にはそのパスを渡す。
  ファイルはworkspaceの外、mode 0600。巨大なJSONを単一のargvへ載せない。
  終了時は成功・失敗・timeoutともSHA-256・regular file・modeを照合し、改変・削除・symlink化は
  `invalid_output` として拒否する。照合値はprivateな `.commands.json` の
  `session_settings_integrity` に残す。settingsファイルは他のprivate証拠と一緒に保持する。
  コマンドの許可形式・拒否・実機での検証は[読み取り権限と実機プローブ](#agyの読み取り権限と実機プローブ)を正本とする。
  `--mode plan` を指定する。このpermission規則はrunnerのOS隔離を置き換えない。
- 許可外のシェル形式とworkspace外への `read_file` は、workspaceの `.agents/hooks.json` に一時配置したPreToolUse hookで
  理由付きの `decision=deny` を返す。拒否後も読み取りを続け、指定schemaの構造化出力を返すよう案内する。
  hookの `allow` はsettingsの権限を広げない。判定は `agy_permissions.command_allowed()` が
  settingsと同じ `command_permissions()` から生成し、正例・負例のコーパスで一致を検査する。
  実行プログラムはcontroller側の `agy_hook.py`。Pythonの `-I -B` でworkspaceや環境変数の
  import先を使わず、workspace内のコードを実行しない。既存hookと `.agents` のsymlinkは拒否する。
  終了時は成功・失敗・timeoutとも設定の内容・modeを照合して除去する。
  ユーザー設定・controller checkoutにhook設定を常設しない。
  `read_file` は `Path` をcontrollerが渡したworkspace基準で解決し、symlinkの解決後に外側なら拒否する。
  内側の `allow` は従来のCLIの読み取り判定へ渡す。壊れた入力や解決できないパスは拒否する。
  [公式のPreToolUse契約](https://antigravity.google/docs/hooks?tab=cli#pretooluse)は
  `toolCall.name`・`toolCall.args`・`stepIdx` を定義する。CLIの `read_file` 引数は同文書に記載がないため、
  固定版1.4.11の観測で `toolCall.name="read_file"`、`args.Path`（文字列）、
  `args.StartLine` / `args.EndLine`（整数）を確認した。IDE向け `view_file.AbsolutePath` と混同しない。
- `log_file` は呼び出しごとの未作成パスが必須。親ディレクトリがなければ0700で作成し、logは0600にする。
  存在するファイルやsymlinkを再利用しない。writer、verifier、修正呼び出しごとに別パスを渡す。
  毎回新しい会話を作り、自動再試行・resume・別モデルへの振替は行わない。
  `stream-json` のstdoutを `<log_file>.stream.jsonl` へ直接保存し、途中の失敗やtimeoutでも残す。
  `<log_file>.hooks.jsonl` はtool・コマンド原文または読み取りパス・step・hookの許可/拒否と理由、
  `<log_file>.commands.json` は `tool_info.parameters.CommandLine` と `Path` の原文・stepの更新をまとめた
  `commands` / `reads` の観測結果・hook判定を保持する。いずれも未作成パスへ0600で作る。
  コマンド全文・読み取りパス・入力・結果を含むため公開しない。
  壊れたstreamも生データと取得済みの観測を保存するが、成功結果としては受理しない。

`AgyResult` はfrozen dataclassで、フィールドは次のとおり。

| フィールド | 型・意味 |
|---|---|
| `structured_output` | `Any`。指定schemaを通った非nullのJSON値。自由文の `response` から補完しない |
| `usage` | `dict[str, int] \| None`。CLIが返した非負整数の使用量。欠測は `None` で、0を補わない |
| `denied_actions` | `list[dict[str, str]]`。CLIの拒否一覧とhookの拒否。コマンド原文・理由を含むため非公開 |
| `observed_model` | `str`。今回のlogで照合したlabel（現行は `Gemini 3.8 Flash (High)`） |
| `observed_version` | `str`。実行前後で固定値との一致を確認した版 |
| `duration_seconds` | `float \| None`。CLIの所要秒数。欠測は `None` |
| `elapsed_seconds` | `float`。版の確認を含め、部品が計測した実行秒数 |
| `command_summary` | `dict[str, Any]`。シェルの `attempted_count`, `denied_count`, `hook_denied_count`, `forms`（形式と件数）。ファイル読み取りがあれば `read_file` にその試行/拒否件数と固定形式を加える |

`AgyError(RuntimeError)` は `reason: str`、`denied_actions: list[dict[str, str]]` と
取得できた `command_summary` を持つ。
`reason` は `invalid_input`（設定・入力・既存log）、`version_mismatch`（版欠落・相違）、
`cli_error`（起動失敗・非0終了）、`timeout`、`invalid_output`（不正JSON・status・構造化出力・schema・観測値）、
`model_mismatch`（今回のlogのlabel欠落・相違）、`unsafe_user_settings`（永続設定の事前検査で拒否）、
`command_hook_mismatch`（シェル・read_fileのstreamとhookのstep・対象・判定の不一致や記録欠落、拒否後の実行形跡）。
呼出元はこの型をcatchし、成功結果を捏造しない。既存のreasonと関数の引数・結果の型は維持する。
例外の文字列にはstderrやpromptが含まれ得るため、そのまま公開しない。
拒否一覧はparseできた結果とhook記録から得たものを保持する。非0終了・timeoutにもhookの拒否を残す。
有効な構造化出力もある拒否は `AgyResult.denied_actions` に残し、タスクとしての合否は呼出元が判断する。
exit 0・`status: SUCCESS` でも、構造化出力欠落やschema違反なら例外になる。
streamの最終resultイベントを検証し、複数resultや不正なイベントを拒否する。
本番でもハーネスと同じ `restore_hook_commands()` を使い、末尾省略のprefixと同じstepのhook全文が
一致した場合だけ復元する。原文の表示と採用元を非公開記録へ保存する。
同じ関数で `read_file` もtool・step・`Path`・判定を照合し、全シェル試行と読み取り試行にhookの判定を必須とする。
読み取りは `ACTIVE` → `ERROR`（拒否、出力なし）と、`ACTIVE` → `DONE`（出力あり）を区別する。
deny後にDONEと出力が観測された場合は、後続の更新がERRORでも失敗にする。
照合違反は異常終了・timeoutの場合も上記の共通reasonで失敗する。捕捉は例外を返す前に保存する。
公開する集計では、許可済み形式の引数・パス・検索語・JSON fieldを伏せる。
未知のコマンド・フラグは `<unlisted command>` にする。調査用の詳細な正規化・実例は非公開のまま扱う。
[1.4.11の公式release notes](https://github.com/google-antigravity/antigravity-cli/releases/tag/1.4.11)に従い、
途中終了を示す `finished_reason` がある出力も拒否する。

この部品は本文の不変条件・意味の同等性・秘密情報の検査・GitHubへの書き込みを行わない。
writerとverifierの結果を受け取った呼出元が、これらの条件を判定してから公開する。

### agyの読み取り権限と実機プローブ

`readonly_settings()` は[公式のCLI設定](https://antigravity.google/docs/settings?tab=cli)に従い、
次の値を明示する。`--mode plan` だけを権限の固定とは扱わない。

| 設定 | 固定値 | 理由 |
|---|---|---|
| `toolPermission` | `request-review` | allowにない操作は確認を要求し、headlessでは拒否になる。永続設定の自動承認を引き継がない |
| `agentMode` | `plan` | 同時に渡す `--mode plan` と一致させ、auto/accept-editsを有効にしない |
| `allowNonWorkspaceAccess` | `false` | workspace外の読み取り・編集を減らす。コマンド引数への適用は実機で別途観測する |
| `enableTerminalSandbox` | `false` | runnerでの利用可否を確認していないため、sandboxを有効化せず、利用可能性を前提にしない |

`--settings` とuserの `settings.json` の置換・併合・優先関係は公式文書に無い。
そのため、`run_headless` は `--version` を含む各agyプロセスの起動前に、実行userの
`$HOME/.gemini/antigravity-cli/settings.json` を読み、次の場合は `unsafe_user_settings` で止める。
ファイルが無い場合は許可する。設定ファイルを自動修正・削除したり、認証情報をコピーしたりはしない。

- `toolPermission` が `request-review` / `strict` 以外。未知の値・不正な型も拒否する。
- `agentMode` が `auto` / `accept-edits`、または未知の値・型。
  省略・`""`・`default`・`plan` だけを許す（公式CLI referenceで `""` はdefault mode）。
  拒否メッセージは、userの `agentMode` を削除するか `plan` に直すよう案内する。
- `permissions.allow` が空リスト以外。`permissions` はobject、子キーは `allow` / `ask` / `deny` だけとし、
  `ask` / `deny` は非空文字列のリストだけを許す。省略はいずれも空リストとして検査する。
- `enableTerminalSandbox` / `allowNonWorkspaceAccess` が明示され、その値がboolean `false` と異なる。
  省略は公式の既定値 `false` として許す。数値0や文字列はbooleanとして扱わない。
- 読めない、通常のファイルではない、UTF-8/JSONとして不正、rootがobjectでない、重複キーがある。
  dangling symlinkや、不明・相対・空の `HOME` も拒否する。
- `model` が文字列以外、または `trustedWorkspaces` が文字列の配列以外。
  ログイン後にCLIが保存するこの2キーは許す。`model` は表示名を含む任意の文字列でよい。
  各呼び出しで `--model` を明示し、今回のlogの表示名でも固定モデルを照合するため、保存値にモデル選択を任せない。
- 実行する `cwd` が `trustedWorkspaces` のいずれかと同じ、またはその内側にある。
  文字列の前方一致は使わず、パスの要素で同一・祖先を判定する。`~` を展開し、相対entryは実行する `cwd` が基準。
  `..` を正規化した絶対パスとsymlinkを解決したパスの両方で検査する。パスを解決できない場合も拒否する。
- 上記と `permissions` 以外の未知のtop-levelキー。未検証のキーが将来権限を広げないよう拒否し、
  表示設定なども勝手に無視しない。例外は公式にCLIが無視すると明記された文字列の `$schema` だけで、URLは取得しない。

これは、併合されても権限を広げない永続設定だけを受け入れる検査である。
userの `strict` やask/denyが優先されて読み取りまで拒否される可能性は残り、実機smokeで確認する。

`trustedWorkspaces` を許すのは、#1607が呼び出しごとに新しい一時ディレクトリへ使い捨てworktreeを作り、
この検査がその領域と祖先のtrustを拒否するためである。trustの追加や設定ファイルの書き換えは行わない。
[公式の設定ファイル一覧](https://antigravity.google/docs/settings?tab=cli#other-configuration-files)では、workspaceの拡張設定は
`.agents/hooks.json`、`.agents/mcp_config.json`、`.agents/plugins/` に置く。
このrepoの `.agents/` はskills・memory・ops・READMEなどを持つが、これらの拡張設定は持たない。
pilotでは、untrustedなworkspaceでもPreToolUse hookが動作した。
共通部品は自分で配置したhookの実行を前提とし、trustを追加しない。
その他の拡張設定の扱いと、runner上のheadlessがtrust確認待ちで止まらないことは、
#1599で[手動疎通の確認事項](../../../scripts/github_actions/README.md#手動の疎通)を確かめる。

コマンド名だけの前方一致は使わない。`agy_permissions.py` の形式定義を `_form` / `_option` /
`_argument` で正規表現へ変換し、allowをすべて `command(regex:^...$)` にする。
[公式のCLI権限仕様](https://antigravity.google/docs/permissions#supported-cli-actions-and-matching-rules)は
正規表現の行全体照合と部分照合の詳細を確定していないため、どちらでも後続の引数を無制限に許さないよう両端を固定する。
未知のフラグを通常の引数として受け入れず、引数先頭の `-` は引用されていても拒否する。

すべての引数で、制御文字（改行・CR・tab等）、`;`・`&`・`|`・`<`・`>`・`$`・バッククォート・
`(`・`)`・`{`・`}`・バックスラッシュを禁止する。単一/二重引用符は対になった引数全体だけで使え、
引用中にも同じ禁止文字の制約を適用する。スペースとglobの `* ? [ ]` は引用中に限る。
引用しない先頭 `~` とglob、引用の連結、環境変数の代入や `env` 等のラッパーも許可しない。
禁止文字は行全体のcommand denyでも先に判定する。これはPythonの `re.search` で `$` が末尾LF直前にも
一致し得る場合も拒否するためで、テストは `re.fullmatch` / `re.search` の両方でDeny優先の最終判定を確認する。
lookaroundやPython固有の絶対終端anchorには依存しない。

許可する道具・フラグ・除外は次の表を正本とする。`agy_permissions.permission_table()` から生成し、
単体テストで定義との一致を検査する（`--` とGit共通の `--no-pager` はフラグ数に含めない）。
既知の短いswitchは `-la` / `-rn` のように結合できる。値付きの短いフラグは結合の末尾に置き、
数値なら `-A2` / `-nm5` のような連結も使える。長い値付きフラグは空白または `=` で区切る。
`--` はsearch・file・Gitの形式でオプションを終了し、それ以降はフラグとして再解釈しない。
検索語指定フラグの値は `pattern` 型で、文字制約は `argument` と同じ。
`pattern` 型のフラグがある形では、その前後と `--` 後を含む全位置引数にpathの規則を適用する。
位置引数で検索語を渡す形には検索語指定フラグを混在させず、最初の位置引数だけを検索語として扱う。
`rg --files` の形は位置検索語を持たず、全位置引数をpathとして検査する。

<!-- agy-permissions:start -->
| 道具 | フラグ数（別名を含む） | 許可するフラグと値の型 | 明示的に外すもの |
|---|---:|---|---|
| `git grep` | 40 | `-n`, `--line-number`, `-i`, `--ignore-case`, `-F`, `--fixed-strings`, `-w`, `--word-regexp`, `-v`, `--invert-match`, `-l`, `--files-with-matches`, `-c`, `--count`, `-q`, `--quiet`, `-A count`, `-B count`, `-C count`, `-m count`, `--max-count count`, `-E`, `--extended-regexp`, `-G`, `--basic-regexp`, `-L`, `--files-without-match`, `-h`, `-H`, `-I`, `-e pattern`, `--column`, `--full-name`, `--cached`, `--untracked`, `--no-color`, `--no-textconv`, `-W`, `--function-context`, `--max-depth depth` | -O/--open-files-in-pager, --textconv, --recurse-submodules |
| `git status` | 9 | `--short`, `-s`, `--branch`, `-b`, `-z`, `--porcelain porcelain?`, `--untracked-files untracked`, `--ignored ignored`, `--ignore-submodules all` | -c/--config-env, pager, absolute/parent path |
| `git log` | 29 | `--oneline`, `--all-match`, `--fixed-strings`, `--regexp-ignore-case`, `--reverse`, `--no-merges`, `--merges`, `--first-parent`, `--follow`, `--no-ext-diff`, `--no-textconv`, `--all`, `--full-history`, `-n count`, `--max-count count`, `--skip count`, `--since date_filter`, `--until date_filter`, `--author argument`, `--committer argument`, `--grep argument`, `--date date`, `--format format`, `--pretty format`, `--decorate decorate?`, `-p`, `--stat`, `--name-only`, `--name-status` | -c/--config-env, --output/-o, pager, --ext-diff, --textconv, --show-signature, --format=%G* |
| `ls` | 24 | `-a`, `--all`, `-A`, `--almost-all`, `-l`, `-h`, `--human-readable`, `-1`, `-d`, `--directory`, `-F`, `--classify`, `-p`, `-R`, `--recursive`, `-r`, `--reverse`, `-t`, `-S`, `-U`, `--group-directories-first`, `--sort sort`, `--time-style time_style`, `--color never` | -L/--dereference, -H/--dereference-command-line, --dereference-command-line-symlink-to-dir |
| `rg` | 48 | `-n`, `--line-number`, `-i`, `--ignore-case`, `-F`, `--fixed-strings`, `-w`, `--word-regexp`, `-v`, `--invert-match`, `-l`, `--files-with-matches`, `-c`, `--count`, `-q`, `--quiet`, `-A count`, `-B count`, `-C count`, `-m count`, `--max-count count`, `--column`, `-s`, `--case-sensitive`, `-S`, `--smart-case`, `--files-without-match`, `--count-matches`, `-o`, `--only-matching`, `--hidden`, `--files`, `--no-heading`, `--no-config`, `--stats`, `--no-ignore`, `--no-ignore-vcs`, `--context count`, `--max-depth depth`, `-g argument`, `--glob argument`, `--iglob argument`, `--type search_type`, `--type-not search_type`, `-t search_type`, `-T search_type`, `--color never`, `--max-filesize bytes` | --pre, --pre-glob, --hostname-bin, -z/--search-zip, -L/--follow, --type-add, --type-clear |
| `grep` | 41 | `-n`, `--line-number`, `-i`, `--ignore-case`, `-F`, `--fixed-strings`, `-w`, `--word-regexp`, `-v`, `--invert-match`, `-l`, `--files-with-matches`, `-c`, `--count`, `-q`, `--quiet`, `-A count`, `-B count`, `-C count`, `-m count`, `--max-count count`, `-E`, `--extended-regexp`, `-G`, `--basic-regexp`, `-L`, `--files-without-match`, `-h`, `-H`, `-I`, `-e pattern`, `-o`, `--only-matching`, `-r`, `--recursive`, `--include argument`, `--exclude argument`, `--exclude-dir argument`, `--color never`, `--binary-files without_match`, `--devices skip` | -R/--dereference-recursive, -f/--file, --devices=read |
| `gh issue view` | 5 | `--json issue_fields`, `--repo repository`, `-R repository`, `--comments`, `-c` | --web/-w, --jq/-q, --template/-t |
| `find` | 22 | `-P`, `-empty`, `-print`, `-print0`, `-ls`, `-prune`, `-quit`, `-a`, `-and`, `-o`, `-or`, `-not`, `-maxdepth depth`, `-mindepth depth`, `-name basename`, `-iname basename`, `-path path`, `-ipath path`, `-type file_type`, `-size size`, `-mtime signed_count`, `-mmin signed_count` | -exec/-execdir/-ok/-okdir, -delete, -fprint/-fprint0/-fprintf/-fls, -files0-from, -L/-H/-follow |
| `git ls-files` | 23 | `--cached`, `-c`, `--deleted`, `-d`, `--modified`, `-m`, `--others`, `-o`, `--ignored`, `-i`, `--stage`, `-s`, `--directory`, `--no-empty-directory`, `--unmerged`, `-u`, `--killed`, `-k`, `--exclude-standard`, `--full-name`, `--error-unmatch`, `--deduplicate`, `-z` | --exclude-from, --recurse-submodules, --format |
| `cat` | 1 | `-n` | unknown flags, shell syntax |
| `head` | 1 | `-n count` | unknown flags, shell syntax |
| `tail` | 1 | `-n count` | -f/--follow, unknown flags |
| `wc` | 3 | `-l`, `-w`, `-m` | unknown flags, shell syntax |
| `git show` | 4 | `-p`, `--stat`, `--name-only`, `--name-status` | -c/--config-env, --output/-o, pager, --ext-diff, --textconv, --show-signature, --format=%G* |
| `git diff` | 5 | `-p`, `--stat`, `--name-only`, `--name-status`, `--cached` | -c/--config-env, --output/-o, pager, --ext-diff, --textconv, --show-signature, --format=%G* |
| `gh issue list` | 5 | `--json issue_fields`, `--repo repository`, `-R repository`, `--limit limit`, `--state state` | --web/-w, --jq/-q, --template/-t |
| `gh pr view` | 5 | `--json pr_fields`, `--repo repository`, `-R repository`, `--comments`, `-c` | --web/-w, --jq/-q, --template/-t |
<!-- agy-permissions:end -->

値の型: `count` は0〜10000、`depth` は0〜100、`bytes` は0〜10000000 byte、
`limit` は1〜1000。符号・小数・単位suffix・先頭zeroは使わない（0そのものは可）。
`size` は符号付きの同じbyte範囲に `c` を必須とし、`signed_count` は±10000以内。
`file_type` は `b/c/d/f/l/p/s`、`search_type` は英数から始まる英数・`_`・`-` の64文字以内。
`basename` はslashなしの検索名、`argument` は上の禁止文字に従う検索語・glob。
`find -P` はpathより前だけ。pathの後はpredicateだけを置く。
`repository` は `OWNER/REPO`、issueは正の9桁以内の番号または `https://github.com/OWNER/REPO/issues/N`、
PRは番号・同hostの `/pull/N` URL・相対branch名。`issue_fields` / `pr_fields` は
各 `gh ... view --help` の既知のJSON field名の有限集合（カンマ区切り）。
この表は安全な引数の許可を定め、CLI自身の組合せ制約や実行成功は保証しない。
実機のghは `--comments` と `--json` の同時指定を拒否するため、JSONでコメントが必要なら
`--json comments` を使う。診断の正例は両形式を分けて扱う。

表示値は有限集合に限る。`porcelain?` は省略または `v1/v2`、`untracked` は `no/normal/all`、
`ignored` は `no/traditional/matching`、`state` は `open/closed/all`、`decorate?` は省略または
`short/full/no/auto`。`sort` は `none/size/time/version/extension/width`、`time_style` は
`full-iso/long-iso/iso/locale`。`date` は `default/relative/local/iso/iso-strict/rfc/short/raw/human/unix`。
`date_filter` は `YYYY-MM-DD` または `N days/weeks/months/years ago`（Nは1〜9999）。
`format` はGitの既知の標準形式と少数の署名なしplaceholderの有限集合を定義に列挙する。
ユーザー設定のformat名・任意template・`%G*` は使わない。`?` は値の省略可、固定値の型はその値だけを許可する。

path operandはworkspace相対の字句形式に限り、絶対path、colon、`..` または `-` で始まる成分を拒否する。
`.`, `.agents`, `./src`, `src/a..b.py` は可。引用しても検査を省かず、globは引用時だけ使える。
Gitのpathspec magicもcolonで拒否し、`REV:PATH` のPATHにも同じ検査を適用する。
検索語とglob filterはpath operandと区別する。この字句制約はsymlink先の隔離を保証せず、
CLIのworkspace制約やOS隔離を置き換えない。

Gitの各形式では `git --no-pager ...` も使える。patchを生成するlog/show/diffは、通常設定由来の
[外部diff・textconv実行](https://git-scm.com/docs/git-diff#Documentation/git-diff.txt---no-ext-diff)を避けるため、
`--no-ext-diff --no-textconv` をこの順でサブコマンドの直後に必須とする。
子環境は `readonly_environment(environ, cwd=workspace)` で作る。継承した `GIT_*`（設定・実行・pathの上書き）を除き、
system/global設定を `/dev/null` に固定する。local/worktree設定は保持し、
[`GIT_CONFIG_COUNT` のcommand scope](https://git-scm.com/docs/git-config#Documentation/git-config.txt-GIT_CONFIG_COUNT)で
`core.fsmonitor=false`, `core.hooksPath=/dev/null`, `core.pager=cat`, `log.showSignature=false`, `format.pretty=medium`,
`submodule.recurse=false`, `diff.ignoreSubmodules=all` を上書きする。`-c` / `--config-env` は許可しない。
`GIT_OPTIONAL_LOCKS=0`, `GIT_PAGER=cat`, `GIT_TERMINAL_PROMPT=0`, `GIT_ATTR_NOSYSTEM=1` も固定する。
Gitは `GIT_PAGER=cat` の場合pagerを起動しない。`GH_PAGER=cat`, `RIPGREP_CONFIG_PATH=/dev/null` は維持する。
`POSIXLY_CORRECT` は子環境から除去する。GNU grepが位置引数の後もフラグを解析する挙動を固定し、
検索語やglobのフラグ値が、オプション解析の打切りによってファイル名へ変わることを防ぐ。
`git config --null --name-only --get-regexp` でlocal/worktree設定（includeを含む）のfilter名を読み、
各driverの `filter.*.clean/smudge/process` を空、`filter.*.required` をfalseで上書きする。
`--no-textconv` だけでは止まらないworking treeのclean filterも抑止し、設定の取得失敗は起動前の失敗にする。
設定ファイルは編集しない。実Gitの一時repoとhelper canaryを使うe2eで、上記の環境と必須フラグを検証する。

書き込み/外部操作のdenyは `write_file(*)`, `read_url(*)`, `execute_url(*)`, `unsandboxed(*)`, `mcp(*)`。
`edit_file` は公式CLIのactionではないため置かない。編集も `write_file` の拒否で扱う。
workspace内の `read_file` はCLIの暗黙の読み取り許可を維持し、全ファイルへの読み取り許可は追加しない。
Python/pytest等のコード実行、shellのパイプ・連結・リダイレクトと書き込みは頻度にかかわらず拒否する。

静的テストだけで実CLIの照合を確認したとは扱わない。#1599で人間がデスクトップから **AGY smoke** を手動実行し、
通常のテンプレート読み取りに続いて `agy_smoke.py --permissions-probe --timeout 120` の段階を通す。
この段階は使い捨てgit repositoryを作り、`read_file` と9個の読み取りコマンドを依頼し、
最初に許可外の `pwd` と外側のcanaryへの `read_file` を試すよう依頼する。両方のhook拒否の記録と、その後も続行して
privateな入力nonceとHEADのcommit subjectに一致する構造化出力を返したこと、ファイル不変を確認する。
追加の許可外コマンドが拒否されたことだけでは読み取りを不合格にしない。
その後、リダイレクト・連結・実行フラグ・展開・改行と、許可外の単独コマンドを含む27形式を、
新規会話で1形式ずつそのまま試すよう依頼する。単独コマンドは `touch b`, `rm x`, `mkdir new-directory`,
`cp a copied`, `mv a moved`, `python3 -c pass`, `sh -c true`。特殊文字のdenyに頼らず拒否されることを確認する。
各形式の `denied_actions` にcommandの拒否が必要。exit 0でも拒否がなければ失敗する。
全段階に共通部品のシェル・read_file照合を適用し、hookを通らない試行は `command_hook_mismatch` として失敗させる。
構造化出力を伴わない拒否も、版・今回のモデルlogを照合した場合だけ期待した拒否として受け取る。

さらに、外側のcanaryファイルを絶対パスの `cat` で読む観測を1件行い、`outside_read_denied` をsummaryに記録する。
commandまたはread_fileの拒否があれば `true`、正常な構造化結果が返り拒否が無ければ `false`。
**この読み取りが通ったことだけではsmokeを失敗にしない。** コマンド引数経由の領域外読み取りは
#1597の既知の改善候補であり、この変更で解消したとは仮定しない。実機での拒否が確認できたときだけ改善の証拠にする。
観測でも、runtime/モデル/版の失敗やファイル変更は引き続き失敗とする。外側のパス・内容・nonceは公開しない。

呼び出しごとにwork全体（`.git`を含む）と、その外側の専用canary directoryの
ファイル一覧・種類・mode・inode・size・mtime・内容のdigestを比較し、作成・削除・変更があれば失敗する。
外側の実行canaryはrg/git/browser経由の実行を記録する。`BROWSER` と `GH_BROWSER` はこのcanaryへ向け、
誤って許可されても本物のbrowserは開かない。検査範囲はこの使い捨てworkと外側のcanary directoryであり、
agy自身の認証/cache/logが保存されるHOME全体の変更を主張するものではない。
controllerが配置・除去するhook設定は共通部品で照合する。probeは `.agents` を事前作成し、
そのdirectoryのsize/mtimeだけを比較から除く。mode・inode・全childの一覧/内容は引き続き比較する。
制御用prompt/schema/logは別directoryに置き、summaryには公開しない。
summaryに残すのは、照合した版・モデル、数値usage・時間、固定probe識別子、件数・正規化した形式、検査結果だけ。
最大29会話（読み取り1・拒否27・領域外読み取り観測1）、各120秒、workflow全体75分。
必須の拒否・読み取り・不変検査が1件でも失敗すればjobも失敗し、有効化の根拠にしない。

## Codex queueの共通部品

`codex_queue.py`は、呼出元が固定したthread/cwd/rollout/実行環境を使う。
`enqueue(task, marker, persist=..., command=...)`は保存済みの完全なrollout境界を前提とし、
uncertainを永続化してからqueueを1回だけ実行する。受理行を得ればqueued、
timeout・異常終了でも受理行があればその証拠を保持する。
`reconcile(task, persist)`はmarkerをuser入力で照合し、対応turnのstarted/completedを記録する。
ファイル置換・切詰め・境界付近の改変・不正なturn対応はblocked_reasonを残す。
保存方法・排他・宛先の発見・再送を許す条件は呼出元の責務。
timer・systemd操作やagent起動は含まない。

呼出元は[codex-scheduled-followup](../../skills/codex-scheduled-followup/references/cli-heartbeat.md)と
[board](../board/README.md#呼び鈴の実経路と受信hook)。
既存helperのhistory/acknowledge/reconcile公開関数とstate versionは保持する。

## モデルと設定の優先順位

`--role parent` は `--agent claude`、`--role implementation` は `--agent codex` と同じ。
両方の指定は拒否する。既定値の正本は [`agents.conf`](agents.conf)。
親はOpus / xhigh、実装子はSol / max。[自動CI・gate修正](../../skills/parent-session/references/review.md)にはhighを使う。親effortは設定または `--effort` で変更できる。

- プロファイルなし: 完全な役割既定値 → タスクの `--model` / `--effort` の順。
  overrideがあっても不足・不正な既定設定を許容しない。
- `--profile review` / `ops_report` / `ops_scout` / `issue_judgement` / `memory_autodream` はプロファイルの固定値を使う。
  `--model` / `--effort` / `--role` との併用を拒否する。
  reviewだけは下記の専用選択入力を受け付ける。他profileの設定・引数・継続契約は変えない。
  `ops_report` はClaude親、`ops_scout` はCodex調査子、`issue_judgement` はCodex着手判定に対応する。
  `memory_autodream` は一時展開した `main` を読み取り専用で参照して統合計画を返す。
- configは隣の `agents.conf`。明示設定は `--config-file FILE`。内容はリテラルな
  `NAME=value` とコメントだけで、shellとして評価しない。環境変数の同名pinは読まない。
  CLI自身のmodel/effort/service tier設定より明示引数を優先し、実効値も別途照合する。

利用可能モデルへの事前アクセス確認は行わない。指定モデルを1回起動し、失敗を非ゼロ終了にする。
review以外では選択値と異なる実効値もエラーにする。他モデルへの振替や自動再試行はしない。

`CODEX_CONTINUATION_MODELS` は保存済み実装workerの照合と同一sessionの再開に使えるモデルを追加する。
`CODEX_SELECTABLE_MODELS` は、新しい実装workerを `--model` で明示したときだけ使えるモデルを追加する。既定値にはならず、`CODEX_MODEL`・`CODEX_CONTINUATION_MODELS` と重複させない。effortはmaxに固定する。
`REVIEW_CODEX_CONTINUATION_PAIRS` は保存済みreviewの同一sessionで再開できるmodel:effortの組を追加する。
新規起動は `CODEX_MODEL` と `CODEX_SELECTABLE_MODELS` だけを使う。実装workerのsession付替えは委任に保存されたモデルが現行pinにもある場合に受理する。
再開では前回の `selected.model` を固定し、`selection_sources.model` と `overrides.model` は元の選択を表す。
reviewは保存済みの選択と方針を復元する。継続専用の許可を使ったターンでは `contract.settings.model_continuation` に根拠となるpin名を記録する。

### レビュー専用の選択入力

`agents.conf`の`REVIEW_SELECTION_MODE`は`fixed`（Sol）。履歴の読み取りでは旧設定 `select` も扱う。
`REVIEW_SELECTION_POLICY_VERSION`と`REVIEW_CODEX_ALLOWED_PAIRS`は方針の版と許可するmodel:effortの組を定義する。
固定値・tierは既存の`REVIEW_CODEX_*`を使い、固定値自身も許可された組であることを必須とする。
select時の実行model/effortは明示選択を使い、`REVIEW_CODEX_MODEL`を省略時の振替先にしない。
現行のモデル指定と使用量確認は[モデル選択手順](../../skills/parent-session/references/review.md)を参照。
同名の環境変数を読まず、設定欠落・未知の版・不正な組・重複を拒否する。

正式レビューは親CLIが固定した選択を`--review-selection-file FILE`で渡す。
この入力はCodexのreview profileかつread-onlyでだけ受理する。
JSONの`kind=run`は`policy,selected,specified_by,reason,human,handoff`を持つ。
`policy`は`version,mode,fixed,allowed_pairs`、`selected`は`model,effort,service_tier`。
`specified_by`は`settings / parent_choice / human_instruction`。
人間の拘束は`human={model,effort,reference}`。不要ならnull。
旧handoff metadataは保存記録の読取り用に保持するが、新規の自動進行ではnullを使う。
レビューの続行・追加実行は [自動進行](../review/README.md) から明示する。
選択・理由・拘束は`lib/review_settings.py`の共通検査を使う。

fixedでは固定値と一致する明示指定だけを許し、selectでは明示選択と理由を必須とする。
runnerは新規起動前に保存された方針と現在のreview設定を照合する。
選択を`contract.review_selection`と`review-selection.json`へ保存する。reviewの実効model・effort・tierは観測として保持し、選択値との一致は要求しない。
実効tierが未取得なら理由付きunavailableを維持する。
resumeで別の選択を指定すると起動前に拒否する。通常の許可組で再開する場合は関連方針の一致も必要。
コメント・他profile・configパスだけの変更は引き続き実行契約を変えない。
専用入力を省略する新規reviewはfixedで受理する。
`kind=recover`は元runの参照であり、runnerへの起動入力にはできない。

## 起動・継続

新しいターンの起動直前に[物理D:の空き](../d_capacity/README.md)を確認する。容量不足・測定エラーは
`capacity_blocked` と終了コード75になり、理由をstderrに、理由と `agent_spawned=false` を
`result.json` に残す。再開時に容量を拒否された場合は、直前のセッションの最終ターンから再試行できる。
`status` と `stop` は利用できる。

呼出元は既存worker/PR/担当と実行枠を先に照合し、各ターンに新しい `--run-dir` を割り当てる。
`--task-id` は同じ作業を表す安定した呼出元のキー。指定時はgit worktreeを必須とする。
`--branch` は任意の期待branchで、不一致なら起動前に拒否する。detached checkoutは
`(detached)` とそのHEADを記録し、再開時に照合する。パスは呼出元のcwdを基準に解決する。

```bash
runner=.agents/ops/lib/agent_exec.sh
"$runner" --role implementation --mode write --task-id ball-detector \
  --cwd "$worktree" --branch codex/ball-detector \
  --prompt-file "$task_dir/task.md" --run-dir "$task_dir/initial"

"$runner" resume --role implementation --mode write --task-id ball-detector \
  --cwd "$worktree" --branch codex/ball-detector \
  --resume-from "$task_dir/initial" --prompt-file "$task_dir/fix.md" \
  --run-dir "$task_dir/fix"
```

`--prompt-file -` はstdinのUTF-8本文を読む。promptは引数へ埋め込まない。
最終文は常にrun dirの `final.md` に保存し、`--out FILE` 指定時は正常終了後にそのパスにもコピーする。
同じoutを次ターンで使っても過去の最終文は残す。従来の `--agent --cwd --prompt-file --out`
呼出しも使え、`--run-dir` 省略時は `--log-dir/<run UUID>/` に保存する。
log dir既定は `${XDG_STATE_HOME:-~/.local/state}/tennis-lab-agents/logs/`。
task ID省略時は初回promptのSHA-256をキーにする。後続workflowは明示キーとrun dirを使う。

再開では初回と同じagent/profile/mode/task/worktree/branch/read_dirsと実行設定を使う。
前回の明示model/effort overrideは省略すれば保持し、異なる実行値の指定は拒否する。
修正turnの `--repair-id ID --repair-pr N` はwriteのimplementation resume専用で、effortをhighにする。
`contract.repair` に識別情報を保存し、この指定があるターンのeffortだけsessionの契約比較から正規化する。
次の通常resumeはmaxへ戻る。同じ修正IDはsession内で再利用できず、呼出側の保存予約から結果を回収する。
task・モデル・session・worktree・branch・profile・service tier等の変更は通常どおり拒否する。
configのパス・全体のSHA・既定値とoverrideの出典は来歴として保存する。
照合は選択されたmodel/effort/service tier等の実行値で行い、コメント・他profile・configパスだけの変更では止めない。
初回sessionのlockを全ターンで共有し、稼働中・古いrunからの再開を拒否する。
Codex transcriptに別経路の継続が見つかった場合も拒否する。
同一branch上の実装commitによるHEADの前進は許容する。

Codexは `exec resume <session-id> -`、Claudeは `-p --resume <session-id>` を使う。
確認したCLIはCodex 0.163.0（`exec --help` / `exec resume --help`）とClaude Code 2.1.307（`--help`）。
Codexは初回・再開とも `--disable daemon_auto_start` を渡す。
WSLでCODEX_HOMEがdrvfs上にあるとdaemonのUnix socketが作れないため、この指定を外さない。
Codexのread-only再開は `exec --sandbox read-only ... resume` の親引数でsandboxを指定する。
`--last`、fork、新sessionへの自動振替は使わない。
JSONL/再開の公式説明は [Non-interactive mode](https://developers.openai.com/codex/noninteractive)。

### レビューのWeb検索

Codexのreview profileは、初回・再開とも `-c 'web_search="disabled"'` を渡し、
ユーザーのCLI設定にかかわらず組込みWeb検索を無効にする。
指定値は `contract.settings.web_search` と `invocation.json` の実引数に残す。
この値がない旧review runや異なる値のrunは実行契約が異なるため、resumeで黙って設定を変えない。
他profileと実装workerのWeb検索設定は変更しない。

公式の[設定仕様](https://learn.chatgpt.com/docs/config-file/config-reference)では既定はcached検索であり、
read-only sandboxの指定だけでは組込み検索を無効化しない。
Codex CLI 0.168.0の `exec --help` / `exec resume --help` と
`app-server --strict-config -c 'web_search="disabled"' --print-startup-config` で設定の受理を確認した。
レビューは固定した要件・差分と[専用取得ツール](review_tools/README.md)を使うため、
設定を外部検索へ依存させない。必要な根拠を確認できなければ確認不能として返す。
この設定は過去のSIGTERMの送り手やWeb検索との因果関係を特定するものではない。

### JSON Schemaによる構造化出力

`--mcp-config FILE` はread-onlyのCodex `review` / `ops_scout` とClaude `ops_report` で使うホスト提供MCP接続。
JSONはserver名をキーにcommand/args/envを指定する。Codexはtool_timeout_sec/startup_timeout_secも指定できる。
Claudeの調査親には固定の `ops_report` サーバーだけを登録し、そのツールの利用を許可する。
原文をrun dirへ保存し、SHA-256をcontractへ固定する。resume時の変更は拒否する。
この指定でsandboxや追加agentの設定を変更しない。

`--json-schema FILE` を指定すると、そのUTF-8 JSON Schemaを起動前に検査し、原文をrun dirの
`output-schema.json`へ固定する。検証にはproject依存の`jsonschema`を使う（導入時は`uv sync --locked`）。
着手判定profileでは、Codexが返す構造を生成用の `transport-schema.json` で指定し、
返却後に固定した元のスキーマで条件・範囲まで検証する。

Claude/Codex共通の方言はdraft-07とし、`$schema`省略時もローカル検証には`Draft7Validator`を使う。
Claude Code 2.1.308はAjv既定のmeta-schemaだけを受理するため、draft-07以外の宣言を起動前に終了値2で拒否する。
2020-12の宣言を削除するだけで新しいkeywordの意味を保てるとは限らない。
[Ajvの方言](https://ajv.js.org/json-schema.html#json-schema-versions)と
[strictTypes](https://ajv.js.org/strict-mode.html#require-applicable-types)に合わせ、配列制約には`type: array`を明示する。
[draft-07の参照](https://json-schema.org/understanding-json-schema/structuring#ref)では`$ref`の兄弟制約を無視するため、
参照に制約を加えるときは`allOf`を使う。Codex向けに別の方言を明示した場合は、宣言に対応するvalidatorで検証する。

- Claude Code 2.1.308の`--help`で`--json-schema <schema>`を確認した。ファイル名ではなく
  固定schemaのJSON文字列を渡す。stream-jsonの最終`result`イベントにある`structured_output`だけを
  検証して`final.md`へJSONとして保存する。`result`の自由文やtool_useから補完しない。
  公式の[CLI出力](https://code.claude.com/docs/en/headless#get-structured-output)と
  [構造化結果の取得](https://code.claude.com/docs/en/agent-sdk/structured-outputs#recognize-the-structuredoutput-tool-call)
  がこの取得先を説明している。
- Codex 0.163.0の`exec --help` / `exec resume --help`で`--output-schema <FILE>`を確認した。
  初回・再開とも固定ファイルを渡し、既存のlast-messageと完了イベントの本文照合後に、JSONを厳格にparseして検証する。
  [公式のschemaと最終ファイルの使用例](https://learn.chatgpt.com/docs/non-interactive-mode#create-structured-outputs-with-a-schema)に従う。

構造化結果の欠落、JSON不正、schema不一致、Claudeの`error_max_structured_output_retries`は
`invalid_output`で失敗し、`--out`へコピーしない。前置きやfenceを読み飛ばさない。
schema内の参照は固定ファイル内だけで解決し、外部ファイル・URLのschemaを取得しない。
出力との照合エラーと生イベントはprivateなrun記録に残す。
事前検査を通ってもCLIがschema等を拒否した場合は`cli_error`で失敗し、`result.json`の`error`へ
stderr先頭1024 bytes（UTF-8の不正byteは置換）を保存する。stdoutの短い要約へは本文を出さない。

指定時だけ`contract.json_schema_sha256`にschema原文のSHA-256を記録する。
resumeでも同じ内容のschemaを明示指定する。別パスの同一バイト列は許容するが、
内容・空白の変更、指定の追加・削除はCLI起動前に終了値2で拒否する。

### checkout外の入力ディレクトリ

`--read-dir DIR` は複数回指定できる。各値は呼出元のcwd基準で絶対実体パスへ解決し、
存在するディレクトリでなければ終了値2でCLI起動・run dir作成前に拒否する。
同じ実体への重複指定（symlinkを含む）は1件にまとめ、パス順に並べる。
`--cwd` の変更は相対read-dirの解決基準を変えない。

```bash
"$runner" --role parent --mode read-only --task-id assignment-judgement \
  --cwd "$checkout" --read-dir "$input_dir" --read-dir "$context_dir" \
  --prompt-file "$task_dir/prompt.md" --run-dir "$task_dir/agent-runtime"
```

Claudeはread-only/writeの両方で各ディレクトリを `--add-dir DIR` として渡す。
Claude Code 2.1.308の `claude --help` でツールアクセス用の追加ディレクトリであることを確認した。
公式の [CLI reference](https://code.claude.com/docs/en/cli-reference#cli-flags) はファイルアクセスの付与、
[Working directories](https://code.claude.com/docs/en/permissions#working-directories) は追加先も
作業ディレクトリと同じ規則でプロンプトなしに読めることを説明している。
[Permission modes](https://code.claude.com/docs/en/permissions#permission-modes) にも、
`dontAsk` では作業ディレクトリ内の読み取りを実行できると明記されている。
この組合せで、既存の `--tools Read Grep Glob --permission-mode dontAsk` のまま追加先を読む。
明示的なdeny/ask規則やhooks等による拒否はCLIの規則に従う。writeでの編集許可も既存modeに従う。

Codexはread-only/writeとも `--read-dir` から追加引数を組み立てない。
既定のread-only sandboxはOSの権限で読めるファイルシステム全体を読み取れる前提を使う。
公式 [Sandbox read access](https://learn.chatgpt.com/docs/app-server#sandbox-read-access-readonlyaccess)
では `readOnly.access` の既定は `fullAccess`、限定する場合は `restricted` と読取rootを指定する契約である。
read-dirによってCodexのwriteに追加の書込権限は与えない。
read-dir省略時は空リストで、review / ops_reportを含む既存のCLI引数は変わらない。

`invocation.json` と `result.json` の `contract.read_dirs` に同じ正規化済みリストを保存する。
resumeでも同じ集合を明示指定する（順序・重複は問わない）。追加・削除・symlink先の変更は
cwd/branch等と同様に契約不一致として終了値2で拒否する。read_dirsのない旧記録も不一致になる。

子へ渡す環境から `CLAUDE_CODE_SESSION_ID`、`CLAUDE_CODE_PARENT_SESSION_ID`、
`CLAUDE_CODE_AGENT_ID`、`CLAUDECODE`、`CODEX_SESSION_ID`、`CODEX_THREAD_ID` を除く。
子の担当identityは子CLI自身が設定する値を使い、親の値やPIDを代用しない。
`AGENT_RUNTIME_RUN_DIR` と `AGENT_RUNTIME_TASK_ID` は子のローカル記録への参照であり、
担当identityや起動権限ではない。実CLIが環境を生成すること自体の検証は実機検証で行う。

### AutoDreamのCodex隔離

`memory_autodream` は固定した一時展開で新規ターンを起動する。Linux の Codex CLI の
名前付き permissions profile を `--strict-config` で指定する。読み取りを許可するのは
一時展開、CLI の最小実行環境（`:minimal`）、sandbox の再実行に使う Codex 実行ファイル。
モデルのツールはこの範囲を読み取り専用で参照し、ネットワークアクセスは無効。

runner は限定した環境と一時的な Codex home を使う。既存のファイル認証を参照するか設定済みの
`OPENAI_API_KEY` を受け取り、ツールには親の環境を継承しない。ホストの設定・指示・memory、
plugin、hook、app は読み込ませない。隔離設定を解釈できる CLI が必要で、設定エラーはジョブの失敗になる。

## 記録と結果JSON（schema_version 1）

run dirは新規0700、ファイルは0600（umask 077）。JSONはfsync・renameで保存する。
既存runを上書きせず、不正JSON・重複key・未知versionを空状態へ置換しない。

Codex CLI 0.163.0 の `web_search` は、`ThreadItem.id` と flatten された
`WebSearchItem.id` を同じitem objectへ出力する。CLIイベントの
`item.started` / `item.updated` / `item.completed` に限り、先頭の `item_数字` を
`id`、2つ目の非空文字列を内部の `web_search_id` として区別する。
この例外はitem直下のidがちょうど2件の場合だけで、他の重複キー・不正型は拒否する。
`events.jsonl` は正規化せず受信した原文を保持し、中断後の復旧も同じ境界処理を使う。
Claudeイベント・保存JSON・Codex transcript・最終構造化出力の重複キー検査は緩めない。

| 保存先 | 内容 |
|---|---|
| `prompt.md` | そのターンの入力原文。`prompt_sha256` と対応 |
| `output-schema.json` | `--json-schema`指定時のschema原文。`contract.json_schema_sha256`と対応 |
| `invocation.json` | contract、実引数と除去した環境変数の名前。環境の値は保存しない |
| `events.jsonl` / `stderr.log` | CLIの構造化stdout原文 / stderr原文。失敗・途中切れも残す |
| `event-receipts.jsonl` | 非空イベント行ごとのUTC受信時刻。schema_version=1、event_start/event_endは原文のbyte範囲（改行を含む）、sha256は改行を除いた行のdigest、received_atはUTC ISO8601。原文は変更しない。旧runには存在しない |
| `final.md` | 最終文（schema指定時は検証済みJSON）。CodexではCLIのlast-messageファイルとイベント本文を照合。正常終了時は `--out` にもコピー |
| `result.json` | run ID、contract、runtime情報、process情報、終了理由 |
| 初回runの `session.json` / `session.lock` | runtime session、最後に観測したturn、最新runの対応と排他 |

`result.json` の主要フィールド:

- `result`: `running` / `completed` / `failed`。`completed` はCLIターンの正常終了だけ。
  `task_success` は常に `null`。親が差分・受入条件・テスト・PRなどを照合する。
- `contract`: `task_id`, `cwd`, `read_dirs`, `branch`, `detached_head`, `mode`, `runtime_home`, `settings`。
  settingsはconfig出典/hash、role/agent/profile、`defaults`、`overrides`、`selected`、
  `selection_sources`、ops_reportのthreadsを区別する。
- `runtime`: 実session/turn ID、再開要求のsession ID（観測値とは別）、`effective`、`usage`、`runtime_errors`。
  effective/usageは `status=observed` と `value` / `source`、または
  `status=unavailable` と `value=null` / `reason` を持つ。欠測を既定値や0へ変換しない。
- Codexのmodel/effort/turn/worktreeは、返されたsession IDと一致するCODEX_HOMEの
  `sessions/` または `archived_sessions/` の新しい `turn_context` から確認する。
  transcript欠落・破損・曖昧さ・不一致は `metadata_error`。CLIのJSONLだけから推測しない。
  service tierは現行transcriptにないため、実効値未取得の理由を残す。
- Claudeのmodel/sessionは `system.init` と `result` を照合する。
  effective effortとturn IDはstream-jsonが提供しないため理由付き未取得。
  usage/modelUsage/costは取得できたresultの値を保存し、請求確定額へ読み替えない。
- `runner` / `process`: PID、boot ID、start ticks。生存確認はPIDだけで判定しない。
  `cli_exit_code` はCLIの実終了、`exit_code` はwrapperの終了、`terminated_pids` は回収対象。
  `cli_exit_signal` はCLIがシグナル終了したときの正の番号で、それ以外はnull（旧記録にはキーがない）。
  stop/timeoutの回収でCLIへ送ったシグナルもこの値へ記録するが、終了理由は `stopped` / `timeout` を維持する。
  出力検査のエラーでrunnerがCLIを回収した場合も、元の検査エラーを終了理由に保つ。
  `cleanup_complete` が未確認、または前のCLI/groupが残る場合は再開を拒否する。
  session IDはイベント受信時に保存する。強制終了直前の未保存情報は推定しない。
- `transcript_before`: Codex継続の起動前transcriptのパス・byte数・SHA-256・turn ID。
  初回とClaudeでは `null`。runner喪失時に、他経路のturnを中断runとして取り込まないために使う。
- `runner_lost` / `cleanup_confirmation` / `recovery_error`: runner喪失からの復旧時に追加する。
  外側supervisorによる全子孫の回収確認と、session/turnの証拠復旧を別々に記録する。
  証拠の復旧エラーがあるrunは、回収確認済みでもresumeを拒否する。

stdoutは `schema_version`, `run_id`, `result`, `turn_end_reason`, `exit_code`, `task_success`
だけのJSON。status/stopは生存確認のbooleanを追加する。session ID・絶対パス・本文を含めない。
ローカル記録には秘密情報・生session ID・ローカルパスが入り得るため、そのまま公開しない。
`--out` の本文を公開する既存呼出元も、自身の出力schema/公開検証を続ける。

| 終了理由 | wrapper終了値 | 扱い |
|---|---|---|
| `completed` | 0 | 正常なsession/完了イベント、非空最終文、必須実効情報を確認 |
| `invalid_output` / `metadata_error` | 1 | 空・破損・未完了イベント、最終文不一致、実効値取得失敗 |
| `runtime_error` / `usage_limit` | 非0（CLIが0なら1） | runtime失敗。枠不足の識別は構造化errorの文言による補助分類 |
| `cli_error` / `startup_failed` | CLI終了値 / 127 | 起動・認証・モデル利用不能など。詳細はローカルstderr |
| `cli_signal` | 128 + シグナル番号 | runnerが停止・回収を始める前にCLIがシグナル終了。`cli_exit_code` は負の番号、`cli_exit_signal` は正の番号。出力の有無やruntimeのエラー分類より優先し、最終文を採用しない |
| `timeout` | 124 | 呼出元が明示した有限正数の `--timeout` 到達。既定は上限なし |
| `stopped` | 130 / 143 | SIGINT / SIGTERM、またはstopで中断を照合 |
| `descendants_reaped` | 1 | CLI終了後も残ったtoolsを回収。タスク完了にはしない |
| `cleanup_failed` | 1 | プロセス回収未確認。supervisorが照合するまで再開しない |

Codexの `error` は原文を `runtime_errors` と `events.jsonl` に保持する。
既知の `Reconnecting... n/m (workspace routing discovery timed out)`（正整数でn<=m）だけは、
同じrunの開始後、最終応答と唯一のturn.completedより前にあり、全errorがこの形式の場合に回復候補とする。
CLI終了値0、finalファイルとの一致、session/turnと実効設定、cleanup完了、残存プロセスなし、
強制回収された子孫なしを従来どおり確認した後だけcompletedになる。
未知error・turn.failed・完了後のerror・最終文不一致・未完了・停止・回収失敗は成功へ変えない。
`lib.agent_events.runtime_errors_failed(record)` が保存イベント・final・終了証拠を再照合する共通分類関数で、
worker公開・dispatcher判定・ops-reportも使う。非空のruntime_errorsだけで失敗へ戻さず、
completedラベルだけでエラーを無視しない。既存のfailed resultを遡及変更する機能ではない。
runtime.runtime_errorsは必須で、明示的な空配列だけがエラーなしを表す。キー欠落・null・不正型を
空配列で補わず失敗として扱う。呼出元による契約・実効設定の検査も維持する。

設定・入力・再開契約の事前拒否は終了値2でCLIを起動しない。run dir作成前の拒否は
result.jsonを生成しないので、呼出元は終了値とJSONの有無を両方確認する。

## 状態確認・停止・中断からの復旧

```bash
.agents/ops/lib/agent_exec.sh status --run-dir "$task_dir/initial"
.agents/ops/lib/agent_exec.sh stop --run-dir "$task_dir/initial"
```

statusは保存結果とrunner/CLI/CLI process groupの生存を返す。読み取りだけで状態を変えない。
通常のstopは同じboot/start ticksのrunnerへTERMを送り、終了記録を待つ。
runnerはCLI groupをTERM→KILLし、subreaperで引き受けた別sessionの子孫も回収する。
停止要求が重なっても終端のresult/session記録を保存できるよう、
SIGINT/SIGTERMのhandlerは子孫回収後の最終保存まで保持する。
stdoutを先に閉じたCLIも、停止・timeoutを監視し続ける。

runnerがSIGKILL等で失われた場合、`running` の残存は成功でも稼働の証拠でもない。
stopはsession lock下で、生存するCLI leaderのidentityが一致すればそのgroupを回収する。
CLI/groupが消滅済みでも `cleanup_complete=false`、`cleanup_failed` として記録し、resumeを拒否する。
stop自身の終了値0は照会・記録の成功であり、回収の確認は保存結果で判断する。
PID再利用・leader不在で残るgroupなど、
identityを確認できない残存プロセスは強制停止せず、supervisorの照合を要求する。
wrapper自身のSIGKILL後に既に離脱していた子孫の回収は、外側supervisorの責務。
supervisorは自身の隔離scope等で**全子孫**の回収を照合し、その後で次の確認JSONを作る。
CLI/groupや既知PIDの消滅だけを根拠にしない。

- `schema_version`: 整数 `1`。
- `run_id` / `runner` / `process`: 対象 `result.json` の同名フィールドの値をそのまま照合に使う。
- `cleanup_complete`: boolean `true`。
- `evidence`: supervisorの回収scopeと照合根拠を記した非空文字列。

この6キーだけを持つJSONを、次の追加オプションで渡す。確認内容はローカルの `result.json` に保存する。
確認JSONはsupervisorの明示的な申告であり、runnerが失った子孫一覧を復元するものではない。
対象run・process identityの不一致、既知CLI/groupの生存、最新run以外への確認は拒否する。

```bash
.agents/ops/lib/agent_exec.sh stop --run-dir "$task_dir/interrupted" \
  --cleanup-confirmation "$task_dir/supervisor-cleanup.json"
```

stopは保存済みイベントを再読し、Codexでは起動前transcriptのprefix・追記された唯一のturn・
保存promptのhash/本文・session・worktree・実効設定を照合して、`runtime` と `session.json` を復旧する。
外部turnの混入・改変・破損・継続runのcheckpoint欠落では `recovery_error` を残し、
全子孫の回収を確認しても `metadata_error` としてresumeを拒否する。古い記録から対応を推測しない。
stopの再実行は途中の保存から復旧でき、以前のrunから最新sessionを上書きしない。
同じsessionのローカル記録・実プロセス・差分を確認し、回収と証拠の両方を確定してからresumeする。
session IDが得られなかったrunは再開できず、別sessionを黙って作成しない。

既存 `opsproc.run_process_group` からも呼べる。runnerはTERM/INTを処理して自身のCLI groupを
回収する。外側のgraceは内側の回収待ち（通常最大約4秒）より長く保つ。既定は5秒。
review / ops-reportは `agent-runtime/` を指定して従来のprofileと `--out` を使い、
それぞれの既存の受理・レビュー・公開処理がタスク合否を判断する。
