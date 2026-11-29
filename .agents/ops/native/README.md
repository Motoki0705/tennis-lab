# Stable Core 契約 v1

`tl` は操作ごとに実行世代を固定して共有 Python へ exec する。 `tl-runtime` は設定されたリモートブランチのコードを準備・検査し、有効世代を切り替える。作業対象の repo は設定で指定し、`tl` の呼出元 cwd はそのまま引き継ぐ。確定の経緯は [#2903 の実装計画](https://github.com/Motoki0705/tennis-lab/issues/2903#issuecomment-7257738991) を参照。

## ビルドと導入

対象は Linux。以下はメイン checkout の `.agents/ops/native/` で実行する。Rust 1.95 と依存 crate のローカル cache、Git、Python 3.11 以上を使う。

```bash
"$HOME/.cargo/bin/cargo" build --release --locked --offline
./target/release/tl-runtime init --repo-root "$HOME/projects/tennis-lab"
./target/release/tl-runtime install --from "$PWD/target/release" --link-dir "$HOME/.local/bin"
./target/release/tl-runtime update
./target/release/tl-runtime doctor
```

`init` は絶対パスの `--repo-root` を必須とする。既定値は `--python <repo_root>/.venv/bin/python`、
`--cargo ~/.cargo/bin/cargo`、`--remote origin`、`--branch main`。Python のパスは venv で使うパスを指定する。
同じ設定の `init` は再実行できる。設定を変える保守操作では timer を停止し、`config.json` を明示的に編集した後で `doctor` を実行する。

`install --from DIR` は両コマンドを `bin/tl-<版>` と `bin/tl-runtime-<版>` に置いてから、
`bin/tl` と `bin/tl-runtime` をそれぞれ rename で切り替える。版はデフォルトで両バイナリの
SHA-256 から導出し、`--version LABEL` で指定できる。同じ版を再利用するときはバイト列の一致を要求する。
`--link-dir` を指定すると、そのディレクトリにも両コマンドの入口をリンクする。

`tl-runtime install --units` はメイン checkout の [install_units.sh](../install_units.sh) で
更新用 service と timer をリンクし、user manager を再読込する。ホストへの導入・入口の切替を担当する C5 で
`systemctl --user enable --now tennis-lab-runtime-update.timer` を実行する。
timer は毎分の 0 秒に oneshot を起動し、`systemctl --user start tennis-lab-runtime-update.service` でも即時に更新できる。

## 配置とデータ形式

`RUNTIME_HOME` は `TL_RUNTIME_HOME` で指定し、既定は `~/.local/state/tennis-lab-agents/runtime`。
テストでは一時ディレクトリを指定する。時刻フィールドはすべて UTC の Unix 秒で保持する。

| パス | 内容 |
|---|---|
| `config.json` | `{"schema_version":1,"repo_root":"/abs/repo","remote":"origin","branch":"main","python":"/abs/repo/.venv/bin/python","cargo":"/abs/cargo"}` |
| `active` | `generations/<id>` を指す相対 symlink。有効世代の唯一の正本 |
| `generations/<id>/` | origin/main の確定 commit から作る `git archive` の tree と宣言された native 成果物。ID は台帳の6桁連番、ハイフン、source SHA の先頭12桁 |
| `generations/<id>/.tl-generation.json` | `schema_version: 1`、`id`、`seq`、`source_sha`、`tree_ids`、`launch_protocol: 1`、`created_at`、`verification`。 `tree_ids` はパスから Git object ID への対応 |
| `locks/update.lock` | Supervisor の更新・管理の排他 |
| `locks/gc.lock` | Launcher の世代選択から exec まで共有、GC の走査と rename は排他 |
| `bin/` | Stable Core の版別ファイルと選択 symlink |

manifest の `verification` は `status`、`checks`、`at` を持つ。 `passed` の世代は実行できる。
候補の状態は `pending`、`held`、`rejected` でも記録し、理由がある場合は `reason` と `detail` を保持する。
native を含む世代には `"native":{"<binary>":{"sha256":"<hex>"}}` を追加する。

`index.json` は `schema_version: 1`、`next_seq`、`generations` を持つ。
`generations` のキーは世代 ID、各値は `source_sha`、`state` と、該当する場合に `checked_at`、`reason`、`detail`。
状態は `building`・`verified`・`active`・`retired`・`held`・`rejected`・`removed`。
台帳は `repair` で残存世代の manifest と `active` から再構築できる。回収済み世代や manifest 作成前の履歴は、台帳のバックアップで参照する。

`status.json` は最後の更新周期を記録する。キーは `schema_version: 1`、`at`、`detected_sha`、
`local_main_sha`、`candidate_id`、`candidate_state`、`outcome`、`pending`、`removed`、`maintenance_errors`。
取得前の SHA や候補 ID は `null`。 `pending` は `null` または `{"reason":"…","detail":"…"}`。
`outcome` は `activated`・`unchanged`・`equivalent`・`held`・`rejected`・`pinned`・`disabled`・`failed`。
同じ結果を oneshot の journal に出す。切替後の台帳書込みや GC の障害は `maintenance_errors` に出し、`active` が示す切替結果を保持する。

## Launcher

```text
tl <entry> [args…]
tl --generation <id> <entry> [args…]
tl --dev <source_root> <entry> [args…]
```

通常起動では共有の `gc.lock` を取得し、`active` を一度だけ readlink する。manifest の schema、世代 ID、
launch protocol 1 と `verification.status: "passed"` を照合する。 `--generation` は同じ検査で指定 ID を開く。
`--dev` は指定した作業ツリーの実体パスを使い、`TL_RUNTIME_GENERATION` と `TL_RUNTIME_SOURCE_SHA` を環境から外す。

入口は世代または開発ツリーの `.agents/ops/runtime/entries.json` に置く。
形式は `{"schema_version":1,"entries":{"parent":{"module":"parent"}}}`。
入口名は英小文字で始まり、英小文字・数字・ハイフンを使える。module はドットで区切った ASCII の Python 識別子。
選択後は `execve(config.python, [python, "-P", "-m", module, args…], env)` で実行する。

| 環境変数 | 値 |
|---|---|
| `PYTHONPATH` | `<source_root>/.agents/ops:<source_root>` |
| `TL_RUNTIME_CALLER_PYTHONPATH` | 呼出元の `PYTHONPATH`。未設定なら削除 |
| `TL_RUNTIME_GENERATION`、`TL_RUNTIME_SOURCE_SHA` | 世代 ID、manifest の source SHA |
| `TL_RUNTIME_ROOT`、`TL_REPO_ROOT`、`TL_RUNTIME_HOME` | 実行コード、設定済み repo、運用状態の絶対パス |
| `TL_RUNTIME_LAUNCH_NS` | Launcher 開始時の `CLOCK_MONOTONIC`、ナノ秒 |

`PYTHONHOME` は削除する。Launcher の失敗は終了コード 78 と stderr の1行 JSON
`{"error":"tl_launch_failed","code":"…","detail":"…"}` で伝える。

| 理由コード | 主な原因 |
|---|---|
| `config_missing` | 設定の未作成・読込不能・不正 |
| `no_active_generation` | 通常起動時に `active` が欠落。 `disable` 中もこのコード |
| `active_generation_invalid` | symlink、世代 ID、世代ディレクトリ、manifest または起動用 lock が不正 |
| `launch_protocol_mismatch` | manifest の launch protocol が未対応 |
| `entry_missing` | 入口の指定や対応表が欠落・不正 |
| `exec_failed` | Python の exec または実行環境の組立てに失敗 |

## 更新と回収

1. `update.lock` を排他で試行取得する。競合時は終了コード 0 で終える。
2. `git -C <repo_root> ls-remote` で設定ブランチを検出する。上限は20秒。
3. 取得が必要なら `git fetch --no-tags` で `refs/tennis-lab/runtime/candidate` に取得する。検出と取得の間に branch が進んだ場合は次の周期で扱う。作業ツリー、ローカルブランチ、リモート追跡 ref は保持する。
4. 同じ SHA または active と同じパスの object ID 一式なら、現在の世代を継続する。パスは候補 SHA の `.agents/ops/runtime/generation.json` の `paths` から決める。
5. `.building-<id>` に archive を展開し、候補 manifest を書き、書込ビットを落として `generations/<id>` に rename する。検査前の manifest は `pending`。
6. 候補の環境と cwd で `python -P -m runtime.verify --json` を子プロセスとして実行する。上限は120秒。終了値 0 は合格、1 は `rejected`、3 は `held/state_incompatible`、4 は `held/dependency_mismatch`。検査内容は候補の Python が持つ。結果確定時は候補を準備用パスに戻して manifest を原子的に更新し、再び凍結した状態で公開する。
7. 合格した世代へ `active` を rename で切り替え、台帳と status を更新する。候補の準備・検査に失敗した周期は有効世代を維持する。
8. 同じ SHA を検出した周期も GC を行う。現在のリモート SHA の保留候補は前回の検査から600秒後、または `update --recheck` で再検査する。

`generation.json` は `schema_version: 1` とリポジトリ内の字面どおりの相対 `paths` を持つ。
ディレクトリ全体または単一ファイルを指定できる。native がある場合は次の形式で追加する。

```json
{
  "schema_version": 1,
  "paths": [".agents/ops", "path/to/workspace"],
  "native": {"workspace": "path/to/workspace", "binaries": ["component"]}
}
```

workspace とそのリポジトリ内のビルド入力は workspace tree に含める。Supervisor は設定済み Cargo で
`build --release --locked --offline` を実行し、成果物を `native-cache/<workspace-tree-id>/` に格納する。
世代の `.native/bin/` に成果物をコピーし、manifest に SHA-256 を記録する。ビルド失敗は候補の `rejected` として報告する。

GC は `active`、直近2世代、使用中の世代を保持する。 `pin` と停止中に退避した `active` も保持する。
使用中かどうかは同じユーザーの `/proc/*/environ` の `TL_RUNTIME_GENERATION` と `/proc/*/cwd` で調べる。
`gc.lock` は CLOEXEC で閉じる。Linux が新しい環境を `/proc` に公開するまでの隙間を保護するため、
Launcher は世代ディレクトリの共有 flock も取り、Python のプロセス寿命に結び付ける。
GC は排他区間で `.removing-<id>` へ rename し、削除はその区間の外で行う。
[Linux の exec 処理](https://raw.githubusercontent.com/torvalds/linux/v6.6/fs/exec.c) [ELF の初期化](https://raw.githubusercontent.com/torvalds/linux/v6.6/fs/binfmt_elf.c)

## 管理と手動復旧

| 操作 | 結果 |
|---|---|
| `status` | `active` から得た manifest、`parked`、`pin`、`disabled`、`index`、`last_update` と `errors` を JSON で表示 |
| `pin <id>` | 検査済み世代を現在の依存・stateで再検査して `active` にし、手動指定を保持 |
| `pin --clear` | 手動指定を解除。次の `update` から自動選択 |
| `disable` | `active` を `active.disabled`、台帳を `index.disabled.json` に退避。通常起動を 78 で終了し、更新を停止。明示された `--generation` と `--dev` は使用可能 |
| `enable` | 退避した世代を現在の依存・stateで再検査し、参照と台帳を戻して更新を再開 |
| `repair` | manifest と参照から台帳を再構築 |
| `gc` | その場で更新時と同じ回収を実行 |
| `doctor` | status に設定済み実行ファイル、Git repo、lock、入口表、native の SHA-256 の診断を加える。異常は非0 |

定期更新が止まったら、`journalctl --user -u tennis-lab-runtime-update.service` と `status.json` を確認する。
復旧中の周期更新を止める場合は次を使う。

```bash
systemctl --user stop tennis-lab-runtime-update.timer tennis-lab-runtime-update.service
```

`bin/tl-runtime` を起動できない場合は、`bin/tl-runtime-<版>` のうち信頼できる版を絶対パスで起動する。
版別バイナリも壊れている場合は、正常な checkout のこのディレクトリでオフラインビルドし、`./target/release/tl-runtime` を使う。
その実行ファイルで次の順に復旧する。

1. `doctor` で設定と世代を確認する。台帳が不正なら `repair` を実行し、`status` で照合する。
2. `active` の復旧が必要なら、検査済み manifest のある ID を選んで `pin <id>` を実行し、現在の state で検査が通ったことを確かめる。停止中の正常な世代を戻す場合は `enable` を使う。
3. 上のビルド・導入手順の `install` で Stable Core を再配置する。 `doctor` と `tl parent --help` を確認する。
4. 追従を再開する場合は `pin --clear`、`update`、timer の起動の順に行う。

## 検証

```bash
"$HOME/.cargo/bin/cargo" fmt --all --check
"$HOME/.cargo/bin/cargo" clippy --workspace --all-targets --locked --offline -- -D warnings
"$HOME/.cargo/bin/cargo" test --workspace --locked --offline
```

結合試験は一時 bare origin、候補 Python、独立した runtime home と実 Linux プロセスを使う。
本番 unit・共通 venv・メイン checkout の状態から独立して実行できる。
