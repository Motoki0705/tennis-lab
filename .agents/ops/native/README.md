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

`install --from DIR` は DIR の `tl` と `tl-runtime` を同じ名前で `bin/versions/<版>/` に置いてから、
`bin/tl` と `bin/tl-runtime` をそれぞれ rename で切り替える。版はデフォルトで両バイナリの
SHA-256 から導出し、`--version LABEL` で指定できる。同じ版を再利用するときはバイト列の一致を要求する。
`bin/versions/<版>/` はそのまま `install --from` に渡せるので、前の版へ戻すときに使う（[Stable Core の更新](#stable-core-の更新)）。
`--link-dir` を指定すると、そのディレクトリにも両コマンドの入口をリンクする。

`tl-runtime install --units` はメイン checkout の [install_units.sh](../install_units.sh) で
更新用 service と timer をリンクし、user manager を再読込する。timer の有効化は[初回移行](#初回移行)の順序で行う。
timer は毎分の 0 秒に oneshot を起動し、`systemctl --user start tennis-lab-runtime-update.service` でも即時に更新できる。

## 初回移行

共有venvと `uv.lock` を照合し、上の手順で導入する。`tl-runtime status` の有効世代と `tl lead --help` を確認する。起動時の環境とCLIの対応は [runtime](../runtime/README.md) を参照する。担当中のIssueと名簿の切替は [再開手順](../lead/README.md#切替と再開) に従う。
自動更新は `tl-runtime install --units` と `systemctl --user enable --now tennis-lab-runtime-update.timer` で有効にする。運用unitの導入と廃止済み定義の確認は [ops control](../ops_control/README.md) に従う。

## 常駐serviceの入替え

| service | 区切り | 単一所有 |
|---|---|---|
| `tennis-lab-board-web.service`（`tl lead board web`） | 2秒ごとの確認。受付を止め、処理中の要求を終える | `board/web.lock` |
| `tennis-lab-d-capacity.service`（`tl d-capacity-watchdog`） | 1回の計測の後 | state の `.lock` |

区切りで `active` が起動時の世代と違えば、journal に `{"event":"runtime_handover",…}` を出して終了0する。unit の `Restart=always` が `tl` から新しい有効世代で起動し直す。
二重起動した側は単一所有の lock を取れずに終了するため、同じ仕事を2回処理しない。
git-sync はメイン checkout を更新するだけで、実行中の service を延期させたり止めたりしない。

## 配置とデータ形式

`RUNTIME_HOME` は `TL_RUNTIME_HOME` で指定し、既定は `~/.local/state/tennis-lab-agents/runtime`。
テストでは一時ディレクトリを指定する。時刻フィールドはすべて UTC の Unix 秒で保持する。

| パス | 内容 |
|---|---|
| `config.json` | `{"schema_version":1,"repo_root":"/abs/repo","remote":"origin","branch":"main","python":"/abs/repo/.venv/bin/python","cargo":"/abs/cargo"}` |
| `active` | `generations/<id>` を指す相対 symlink。有効世代の唯一の正本 |
| `activated` | 初回の有効化を記録する空ファイル。公開直前に永続化し、repair と GC 後も保持する |
| `activation.json` | 検査後から有効化の完了まで保持する世代 ID と操作。途中で中断した場合は次の `update` で再検査して再開する |
| `generations/<id>/` | origin/main の確定 commit から作る `git archive` の tree と宣言された native 成果物。ID は台帳の6桁連番、ハイフン、source SHA の先頭12桁 |
| `generations/<id>/.tl-generation.json` | `schema_version: 1`、`id`、`seq`、`source_sha`、`tree_ids`、`spec_sha256`、`launch_protocol: 1`、`preparation`、`created_at`、`verification`。 `tree_ids` はパスから Git object ID への対応。 `spec_sha256` は正規化した世代宣言の指紋。 `preparation` は世代を準備した手順の版（現在は `1`: bytecode の事前生成まで）。欠けた manifest は `0` と読む |
| `locks/update.lock` | Supervisor の更新・管理の排他 |
| `locks/gc.lock` | Launcher の世代選択から exec まで共有、GC の走査と rename は排他 |
| `bin/versions/<版>/` | Stable Core の版ごとの `tl` と `tl-runtime`。`install --from` にそのまま渡せる |
| `bin/tl`、`bin/tl-runtime` | 選択中の版を指す相対 symlink（`versions/<版>/<名前>`）。この形式より前の版は `bin/tl-<版>`・`bin/tl-runtime-<版>` に置いた |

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
`--dev` は指定した作業ツリーの実体パスを使い、世代 ID・SHA・FD を環境から外す。

入口は世代または開発ツリーの `.agents/ops/runtime/entries.json` に置く。
形式は `{"schema_version":1,"entries":{"lead":{"module":"lead"}}}`。
入口名は英小文字で始まり、英小文字・数字・ハイフンを使える。module はドットで区切った ASCII の Python 識別子。
module の `.py` またはパッケージの `__main__.py` が検索パスから物理的に辿れることと、その実体が選択したツリー内にあることを確認する。
入口にはファイル配置で解決できる module を指定する。Python 実行時の `__path__` の書換えを使う入口には、検索パスから辿れる実ファイルを用意する。
確認後は `execve(config.python, [python, "-P", "-m", module, args…], env)` で実行する。

| 環境変数 | 値 |
|---|---|
| `PYTHONPATH` | `<source_root>/.agents/ops:<source_root>` |
| `TL_RUNTIME_CALLER_PYTHONPATH` | 呼出元の `PYTHONPATH`。未設定なら削除 |
| `TL_RUNTIME_GENERATION`、`TL_RUNTIME_SOURCE_SHA` | 世代 ID、manifest の source SHA |
| `TL_RUNTIME_GENERATION_FD` | 世代ディレクトリの共有 flock を保持する FD の10進表記。通常起動は選んだ世代の FD を設定する |
| `TL_RUNTIME_ROOT`、`TL_REPO_ROOT`、`TL_RUNTIME_HOME` | 実行コード、設定済み repo、運用状態の絶対パス |
| `TL_RUNTIME_LAUNCH_NS` | Launcher 開始時の `CLOCK_MONOTONIC`、ナノ秒 |
| `TL_RUNTIME_LAUNCH_PID` | Launcher の PID。exec するので Python の PID と同じ。Python 側はこれで、別のプロセスから受け継いだ変数での起動を見分ける |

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

### 補助プロセスの世代保護

世代から起動した Python が直接の子へ `tl --generation <id>` を渡すときは、同じ環境変数を引き継ぎ、
FD を `subprocess` の `pass_fds` に含める。親子で同じ open file description を保持するため、
親の終了後も子が取得した共有 flock が途切れず、子の Python まで引き継がれる。

```python
fd = int(os.environ["TL_RUNTIME_GENERATION_FD"])
subprocess.Popen(child_command(entry, *args), pass_fds=(fd,))
```

`--generation` は指定された FD と選んだ世代ディレクトリの device と inode を照合する。FD が無効または対象が違う場合は
`active_generation_invalid`、終了78。通常起動と `--dev` は受け取った変数を捨て、それぞれの実行環境を設定する。
`systemd-run` のように独立した process manager から起動する場合は FD を渡せないため `TL_RUNTIME_GENERATION_FD` を外す。
その場合の `tl --generation <id>` は自分で共有 flock を取り、すでに回収された世代なら `active_generation_invalid` と終了78を返す。
[Python の `subprocess.pass_fds`](https://docs.python.org/3.11/library/subprocess.html)

## 更新と回収

1. `update.lock` を排他で試行取得する。競合時は終了コード 0 で終える。
2. `git -C <repo_root> ls-remote` で設定ブランチを検出する。上限は20秒。
3. 取得が必要なら `git fetch --no-tags` で `refs/tennis-lab/runtime/candidate` に取得する。検出と取得の間に branch が進んだ場合は次の周期で扱う。作業ツリー、ローカルブランチ、リモート追跡 ref は保持する。
4. 同じ SHA なら現在の世代を継続する。新しい SHA では、パスの object ID 一式と `spec_sha256` が両方一致すれば継続する。パスは候補 SHA の `.agents/ops/runtime/generation.json` の `paths` から決める。どちらの継続も、有効世代の manifest の `preparation` がこの Supervisor の版以上のときだけ行う。古い Supervisor が準備した世代は、同じ SHA でも新しい ID で準備し直して切り替える。
5. `.building-<id>` に archive を展開し、候補 manifest を書き、書込ビットを落として `generations/<id>` に rename する。検査前の manifest は `pending`。書込ビットを落とす前に、設定済み Python で `python -I -m compileall -q -j 0 -o 0 --invalidation-mode unchecked-hash .` を実行する。凍結した世代には `__pycache__` を書けず、事前生成がないと起動のたびに import する全 module を compile し直すため。Launcher は `-O` なしで起動するので最適化 level は 0。`unchecked-hash` は source を照合せずに pyc を使う。凍結後の tree は変わらず、timestamp 方式は archive の mtime に依存し、checked-hash は import のたびに source を読み直すため選ばない。compile に失敗した候補は `rejected`。
6. 候補の検索パスから `runtime.verify` のソースを確認し、候補の環境と cwd で `python -P -m runtime.verify --json` を子プロセスとして実行する。ソース欠落は `rejected`。実行上限は120秒。終了値と再検査の間隔は [runtime の検査契約](../runtime/README.md#候補の検査) を参照。
7. 合格した候補の有効化を記録し、対応世代で [共有board DBを確認・移行する](../board/README.md#共有dbのschemaを更新する)。結果確定時は候補を準備用パスに戻して manifest を原子的に更新し、再び凍結した状態で公開する。合格した世代へ `active` を rename で切り替え、台帳と status を更新する。候補の準備・検査・移行に失敗した周期は有効世代を維持する。
8. 同じ SHA を検出した周期も GC を行う。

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
`spec_sha256` はパス末尾のスラッシュをそろえ、`paths` と `native.binaries` を整列した宣言の SHA-256。
`generation.json` が展開対象外の場合も、宣言の変更を検出する。旧 manifest も読み取れる。新 SHA との同等判定には両方の指紋が必要になる。

GC は `active`、直近2世代、使用中の世代を保持する。 `pin` と停止中に退避した `active` も保持する。
`activation.json` がある間は途中の世代を復旧に使うため、GC を見送る。
使用中かどうかは同じユーザーの `/proc/*/environ` の `TL_RUNTIME_GENERATION` と `/proc/*/cwd` で調べる。
`gc.lock` は CLOEXEC で閉じる。Linux が新しい環境を `/proc` に公開するまでの隙間を保護するため、
Launcher は世代ディレクトリの共有 flock も取り、Python のプロセス寿命に結び付ける。
GC は排他区間で `.removing-<id>` へ rename し、削除はその区間の外で行う。
[Linux の exec 処理](https://raw.githubusercontent.com/torvalds/linux/v6.6/fs/exec.c) [ELF の初期化](https://raw.githubusercontent.com/torvalds/linux/v6.6/fs/binfmt_elf.c)

## 管理と手動復旧

| 操作 | 結果 |
|---|---|
| `status` | `active` から得た manifest、`parked`、`pin`、`disabled`、有効化途中の `activation`、`index`、`last_update` と `errors` を JSON で表示 |
| `pin <id>` | 検査済み世代を現在の依存・stateで再検査して `active` にし、手動指定を保持 |
| `pin --clear` | 手動指定を解除。次の `update` から自動選択 |
| `disable` | `active` を `active.disabled`、台帳を `index.disabled.json` に退避。通常起動を 78 で終了し、更新を停止。明示された `--generation` と `--dev` は使用可能 |
| `enable` | 退避した世代を現在の依存・stateで再検査し、参照と台帳を戻して更新を再開 |
| `enable --generation <id>` | 停止中に指定した検査済み世代を再検査して有効化。停止前の pin を解除し、台帳と自動更新を復帰 |
| `repair` | manifest と参照から台帳を再構築 |
| `gc` | その場で更新時と同じ回収を実行 |
| `doctor` | status に設定済み実行ファイル、Git repo、lock、入口表、native の SHA-256 の診断を加える。異常は非0 |

定期更新が止まったら、`journalctl --user -u tennis-lab-runtime-update.service` と `status.json` を確認する。
復旧中の周期更新を止める場合は次を使う。

```bash
systemctl --user stop tennis-lab-runtime-update.timer tennis-lab-runtime-update.service
```

`bin/tl-runtime` を起動できない場合は、`bin/versions/<版>/tl-runtime`（この形式より前の版は `bin/tl-runtime-<版>`）のうち信頼できる版を絶対パスで起動する。
版別バイナリも壊れている場合は、正常な checkout のこのディレクトリでオフラインビルドし、`./target/release/tl-runtime` を使う。
その実行ファイルで次の順に復旧する。

1. `doctor` で設定と世代を確認する。台帳が不正なら `repair` を実行し、`status` で照合する。
2. `status.activation` があれば、原因を解消して `tl-runtime update --recheck` で記録された切替を再開する。切替の記録が無い状態で運用済みの `active` が失われると `update` は異常終了する。検査済み manifest のある ID を選び、`pin <id>` で再検査して復旧する。停止中は `enable` で退避した世代を再検査する。その世代が非互換なら、`enable --generation <id>` で別の検査済み世代を指定して復旧する。
3. 上のビルド・導入手順の `install` で Stable Core を再配置する。 `doctor` と `tl lead --help` を確認する。
4. 追従を再開する場合は `pin --clear`、`update`、timer の起動の順に行う。

### Stable Core の更新

`native/` の変更は世代の更新では入れ替わらない。メイン checkout を更新した後、そのディレクトリで次を実行する。

```bash
"$HOME/.cargo/bin/cargo" build --release --locked --offline
./target/release/tl-runtime install --from "$PWD/target/release" --link-dir "$HOME/.local/bin"
tl-runtime doctor
tl lead --help
```

`install` は版別ファイルを置いてから選択 symlink を rename で切り替える。実行中のプロセスは起動時の実行ファイルを使い続け、次の起動から新しい版になる。
新しい版に問題があれば、前の版の `bin/versions/<版>/` を `install --from` に指定するか、前の commit でビルドし直して戻す。
この形式より前の版（`bin/tl-<版>` と `bin/tl-runtime-<版>`）は、一時ディレクトリへ名前を `tl` と `tl-runtime` にして写してから渡す。版の名前は中身から同じものが導かれる。

```bash
home=~/.local/state/tennis-lab-agents/runtime
old=$(mktemp -d)
cp "$home/bin/tl-<版>" "$old/tl" && cp "$home/bin/tl-runtime-<版>" "$old/tl-runtime"
"$home/bin/tl-runtime" install --from "$old" --link-dir "$HOME/.local/bin"
```

前の版の Supervisor は `preparation` を書かない。その版で作った世代は、新しい版に戻した後の `update` で準備し直される。

## 検証

世代ごとの担当名簿の入出力と状態形式は [担当名簿の契約](tl-registry/README.md) を参照。

```bash
"$HOME/.cargo/bin/cargo" fmt --all --check
"$HOME/.cargo/bin/cargo" clippy --workspace --all-targets --locked --offline -- -D warnings
"$HOME/.cargo/bin/cargo" test --workspace --locked --offline
```

結合試験は一時 bare origin、候補 Python、独立した runtime home と実 Linux プロセスを使う。
本番 unit・共通 venv・メイン checkout の状態から独立して実行できる。

開発 worktree の Python 試験では、その worktree の root でバイナリを準備する。
`tl-registry` は担当名簿を使う試験、`tl` と `tl-runtime` は共有board DBの移行を有効化まで通す試験で使う。

```bash
"$HOME/.cargo/bin/cargo" build --manifest-path .agents/ops/native/Cargo.toml --target-dir .native/target --release --locked --offline -p tl-registry -p tl-runtime
install -d .native/bin
install -m 755 .native/target/release/{tl,tl-runtime,tl-registry} .native/bin/
```
