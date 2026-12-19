# 研究・ローカル運用の共通部品

[旧世代の固定中](../../README.md#旧世代の担当と新規の研究処理を並行する場合)は、以下の `tl` を新しいチェックアウトのルートで `tl --dev "$PWD"` に読み替える。

## 研究用の読み取り専用実行

[research_run.sh](research_run.sh) は `tl research-run` を起動元と同じ世代・開発ツリーで実行する。研究の入力と出力形式に合わせて1回だけ実行し、モデルと推論強度は [agents.conf](agents.conf) で固定する。

| `--profile` | 対象と制約 |
|---|---|
| `research_knowledge` | [文献調査](../../skills/research-session/references/external-knowledge.md)。Git管理外の入力に限定し、Claudeのファイル読み取りだけを許可 |
| `corpus_curation` | コーパス審査。Codexの読み取りを指定パケットと実行に必要なファイルに絞り、ネットワークを無効化 |
| `event_vlm` | [動画評価](../../../src/tasks/event_vlm/web_events/README.md)。Codexを読み取り専用で起動する。`--read-dir` はパスの検査と記録に使い、CLI の読み取り範囲は変更しない。証拠のパスはプロンプトにも記載する |

`--cwd DIR --prompt-file FILE --run-dir DIR` を指定する。標準入力は `--prompt-file -`。`--json-schema FILE` を指定したら保存したスキーマと出力を照合する。起動前にDドライブ容量を検査する。容量不足は終了75で記録する。

依頼文や会話記録をGitに取り込まないよう、実行先はチェックアウトの外に置く。チェックアウト内では `outputs/` や `data/tennis_domain_corpus/` など、ディレクトリごとGitの無視対象で追跡ファイルがない場所を使う。`--log-dir` 配下の自動作成先も含め、起動前にディレクトリと個々の出力先をGitに照会する。依頼文・生ログ・回答・指定したスキーマ・実行記録とその一時ファイル・`--out` の回答コピーのどれか一つでも収集対象なら、書き込み前に拒否する。例えば `run/*` と `!run/final.md` を併用すると回答が収集対象になる。

`CODEX_HOME`（既定 `~/.codex`）と `CLAUDE_CONFIG_DIR`（既定 `~/.claude`）は Git 作業ツリーの外に置く。相対指定は `--cwd` を基準に絶対パスへ解決し、実行記録の `runtime_home` と子プロセスの設定を一致させる。起動前に Codex の `sessions`・`archived_sessions` と Claude の `projects` について、リンク先を含め Git 作業ツリーへの保存を防ぐ。単発の文献調査では Claude の `--no-session-persistence` で会話の保存も無効にする。

Codex の SQLite 保存先は `CODEX_SQLITE_HOME`（既定 `CODEX_HOME`）、ログは `CODEX_HOME/log` に固定する。SQLite ファイルと付随ファイル（両方の保存先の直下と `sqlite/`）、ログ、履歴、会話索引、`shell_snapshots`、`memories`、`config.toml`、`auth.json` もリンク先を含めて Git 作業ツリーの外に置く。設定ファイルに別の保存先があっても、起動時に検査した場所を使う。追加のトレース・プラグイン計測・端末ログの出力先は子プロセスに引き継がない。

実行先の `result.json` に選択値と観測できた実効値、使用量、終了理由、プロセスの回収状態を保存する。未観測の値は理由付きで区別し、観測できたモデルや推論強度が設定と異なれば失敗する。成功時の回答は `final.md`。`events.jsonl` と `stderr.log` は非公開の調査用。状態確認は `tl research-run status --run-dir DIR`、停止は `tl research-run stop --run-dir DIR`。監視プロセスを失った場合は子孫の終了証拠がそろうまで回収済みにしない。

## ナレッジ記録専用PRのCI

`PYTHONPATH=.agents/ops` で [`lib.knowledge_ci`](knowledge_ci.py) を利用できる。
`classify_pr(root: Path, *, head_sha: str, base_sha: str, merge_sha: str) -> Scope` に
PRのHEAD、現在のマージ先、GitHubのテスト用マージコミット（`refs/pull/<number>/merge`）の完全SHAを渡す。
全履歴の取得済みリポジトリで、両親を照合し、分岐点からHEADまでとマージ先からテスト用マージコミットまでの
全差分を調べる。renameの両端と削除を含む。`Scope.records_only` と `Scope.reason` を返し、範囲外の変更や
比較を確定できない場合は理由を返す。対象は `knowledge/nodes/`、`runs/`、`reading_library/`、
`citation_map/`、`reports/`、`research/` の通常ファイルと `knowledge/summary.md`。`.sequence` とrun同梱の再現スクリプトも含む。

## ローカルジョブ

[local_jobs.py](local_jobs.py) はCPU・メモリの枠を [pytest_locked.sh](../pytest_locked.sh) と共有し、GPUを使わない長時間の処理をユーザーのsystemdで実行する。

```bash
tl local-jobs start --name focused-tests --cwd "$PWD" -- .agents/ops/pytest_locked.sh -n 2 tests/unit/agents_ops/test_local_jobs.py
tl local-jobs status <job_id>
```

標準の保存場所は `$XDG_STATE_HOME/tennis-lab-agents/parent-sessions/local-jobs`（既定の基点は `~/.local/state`）。環境変数の記録やログを保護するため、新規ジョブの保存場所はGit作業ツリー外に置く。独自の保存場所を使う場合は `TL_LOCAL_JOBS_DIR` に以前と同じ絶対パスを指定する。終了後は `state` と `exit_code`、`log_path` を照合する。

`local-jobs` の公開操作は `start` と `status` のみ。停止の許可を受けた担当は、`status` が返す作業場所と unit が当該ジョブのものか確認し、`systemctl --user show "$unit" -p ExecStart -p ActiveState -p MainPID` で実体を照合する。実行中で対象が一致した場合だけ `systemctl --user stop "$unit"` を使い、unit とジョブの両方で終了・回収を確認する。

## 運用入口の起動

運用コードの入口はすべて `tl <entry>` で起動する。入口名とmoduleの対応は
[entries.json](../runtime/entries.json)、起動・補助プロセス・開発モードの契約は
[Stable Core](../native/README.md#launcher) が正本。systemd unit・hook・Skill・文書も同じ入口を使う。

入口moduleは [runtime.entry](../runtime/entry.py) で起動環境を確かめてから本体をimportする。
`tl` の環境も明示した開発モード（`tl --dev <source_root>`）の環境もない直接起動は、
stderrへ `{"error":"runtime_launch_refused","code":"runtime_launcher_required",...}` を出して終了78で拒否する。
新しい入口は entries.json に1行加え、薄い入口moduleを置く。本体と同じmoduleを入口にする場合は、
`if __name__ == "__main__":` の先頭で `runtime.entry.require()` を呼ぶ。

```python
"""Validate the tl launch before loading the CLI implementation."""

from runtime.entry import run

if __name__ == "__main__":
    run("<package>.cli_impl")
```

子の運用コマンドは `runtime.context.child_command(entry, ...)` で親と同じ世代（開発モードでは同じ作業ツリー）に固定する。
gitの既定の作業先は `runtime.context.repo_root()`（`TL_REPO_ROOT`）。
state rootは `${XDG_STATE_HOME:-~/.local/state}/tennis-lab-agents`（`lib.state_files.state_root()`）。

`opsproc.run_process_group()` の任意引数 `cancel` は `threading.Event`。
set済みなら起動せず、実行中のsetはprocess groupを停止・回収して `ProcessCancelled(CommandError)`
を送出する。timeout・通常終了の回収と、cancelを指定しない既存呼出の動作は保持する。
呼出元はrequest取消・service停止のEventを接続し、後段commitとの同期を別途行う。

## agyの共通呼び出し部品

`agy_headless.py` は `research_run.sh` とは独立した、issue補足追加と引用読解用の同期Python API。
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
