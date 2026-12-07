# Python 運用 runtime

[契約 v1](https://github.com/Motoki0705/tennis-lab/issues/2903#issuecomment-7257738991) に従い、`runtime.context` は `TL_RUNTIME_ROOT` を実行コード、`TL_REPO_ROOT` を Git 操作の基点に使う。呼出元 cwd は相対入力ファイルの解決に使える。

入口は `tl <entry>` か明示した開発起動（`tl --dev <tree> <entry>`、または `tl` のない GitHub Actions で checkout を3変数に指定した環境）だけで動く。各入口は運用処理の前に `runtime.entry.require()` を呼び、Launcher の変数がない起動を終了78と stderr の1行 JSON `{"error":"runtime_launch_refused","code":"runtime_launcher_required",…}` で拒否する。checkout からの暗黙の実行はない。例外は training queue が単体で配る `lib/d_capacity.py` だけ。

入口のファイルは、パスを指定した起動（`python .agents/ops/parent/__main__.py` や旧 hook の `python …/board/claude_hook.py`）を、最初の文で `__spec__ is None` から見分け、何も import せずに同じ終了78と `runtime_launcher_required` の JSON で拒否する。`tl` は `-m` で起動するので `__spec__` がある。例外は agy の PreToolUse hook（`lib/agy_hook.py`）と explain-html の `explain_html/no_tools.py` で、hook を書いた tree のファイルを `python -I -B` でパスから起動する検査の子なので、この拒否を持たない。

Launcher 経由では `TL_RUNTIME_ROOT`・`TL_REPO_ROOT`・`TL_RUNTIME_HOME` が必須。世代 ID と source SHA の両方があるときは世代、両方がないときは明示開発モードになる。必須項目が欠けている場合や `runtime` が `TL_RUNTIME_ROOT` の外から読み込まれた場合は `runtime_environment_invalid` を返す。
`require()` は Launcher の変数が自分の起動のものかも確かめる。`TL_RUNTIME_LAUNCH_PID` が自分の PID と違えば、別のプロセスから受け継いだ変数で直接起動されたので `runtime_environment_inherited` で拒否する。世代起動では、`TL_RUNTIME_GENERATION_FD` が開いていて、その世代のディレクトリを指すことも求める（無い・閉じた・別の場所は `runtime_environment_invalid`）。Launcher の変数を持つプロセスがほかのツール（agy など）を起動するときは `checkout_environment()` で変数を外し、呼出元の `PYTHONPATH` を戻す。

- [entries.json](entries.json) に `tl` の入口と Python module を登録する。`<source_root>/.agents/ops` または `<source_root>` から実体の `.py` か package の `__main__.py` を解決できるようにする。`--help` は外部操作の前に完了する。
- [generation.json](generation.json) に archive の対象を列挙する。prompt、schema、設定などの実行資産は世代のパスから読む。
- `child_command(entry, *args)` は同じ世代 ID または `--dev` ソースを指定する。直接起動は `run()`・`popen()` を使い、既存の `pass_fds` に `TL_RUNTIME_GENERATION_FD` を加える。変数がない世代では、指定した ID の共有 flock を子の Launcher が取得する。変数が不正なら `runtime_environment_invalid` で起動を拒否する。
- systemd の transient unit にはコマンドの `argv` を渡し、`UnsetEnvironment` に `TL_RUNTIME_GENERATION_FD` を指定する。その世代が回収済みなら Launcher が終了78を返す。常駐処理は処理の区切りで `active_changed()` を呼べる。
- worker や任意のローカルコマンドには `checkout_environment()` で Launcher の変数を取り除いた環境を渡す。worker の Python は割り当てられた worktree から動く。
- `caller_pythonpath()` は `tl` を呼んだプロセス自身の `PYTHONPATH` を返す。呼出元が指定した信頼する adapter（explain-html の `--validator` など）は、起動したソースの後ろにこのパスを足して import する。
- 常駐 service は [resident.py](resident.py) を使う。`handover_due(entry)` は処理の区切りで `active` を一度読み、別の世代なら journal へ `runtime_handover` を出して真を返す。呼出側は次の仕事を受け付けずに終了0し、unit の `Restart=always` が新しい世代で起動し直す。`single_owner(path)` は寿命の間だけ非待機の排他 flock を持つ。event loop の service は `Watcher` が別スレッドで確かめ、停止関数で受付を止める。開発起動は入れ替わらない。
- `update_kick.kick()` は merge の確定後に `systemctl --user start --no-block tennis-lab-runtime-update.service` を依頼し、結果を `requested`・`failed`・`skipped` で返して例外を投げない。依頼に失敗しても60秒の timer が同じ merge を取り込む。
- 親CLIの `runtime` は実行モードを返す。世代起動では世代 ID、source SHA、操作開始時の `status.json` の `pending` も返す。初回更新前などでファイルが無いときの `pending` は `null`。読み取り不能や不正な JSON は `runtime_status_invalid` で報告する。
- 世代起動の親CLIは、agent セッションの識別子がある応答に `skill_notice` も付ける（[skill_notice.py](skill_notice.py)）。セッションごとに最後に確認した世代と、`.agents/skills` の Markdown の節ごとの SHA-256 を親の state 配下 `skill-notices/` に保存する。state の無いセッション（C5 以前から動くセッション、または最初の応答）には一度だけ、`since_generation` が `null`・`changes` が空で、その世代の全 `SKILL.md` を `reread` に並べた通知を返し、その世代を基準にする。同じ世代、または manifest の `.agents/skills` の tree ID が同じ世代では state を1回読むだけで `null` を返す。tree が変わったときだけ節を比べ、`changes`（追加・変更・削除の節）、`reread`（読み直すファイル）、`summary` を返す。`reread` は通知した世代の tree 内の絶対パスで、古い checkout を cwd にしたセッションも新しい本文を読める。観測では保存せず、通知を載せた応答を stdout へ書き終えてから保存する（`acknowledge`）。書き出せずに終わった応答（中断・出力先の切断）の通知は次の応答に残る。保存は観測時の state からだけ進め、遅れて終わった応答がセッションを古い世代へ戻すことはない。通信はしない。セッションのない timer や人間の操作では `null`、開発起動の応答には付けない。state の破損は `skill_notice_state_invalid`。

## 候補の検査

`python -P -m runtime.verify --json` は候補の起動環境で実行する。

| 終了値 | Supervisor の扱い |
|---|---|
| 0 | 合格 |
| 1 | `rejected/verification_failed`（入口・コード・検査自体の異常） |
| 3 | `held/state_incompatible`（運用 state の非互換） |
| 4 | `held/dependency_mismatch`（共有 Python 環境と依存の不一致） |
| 75 | `held/registry_lock_busy`（`registry.lock` を30秒以内に共有取得できなかった） |

`registry_lock_busy` では準備済み候補を次回の通常 `update`（運用の timer は毎分）で再検査する。ほかの `held` は前回の検査から600秒後または `update --recheck` で再検査する。終了75に未対応の Supervisor は `update_failed` を記録し、次の周期に候補を準備し直す。

依存検査は Python の版と、`dependencies.py` に列挙した運用依存および現在の環境で有効な推移依存の版を、候補の `uv.lock` と照合する。運用モジュールが依存を追加したときはこの列挙も見直す。

State 検査は通常の `XDG_STATE_HOME` 配下で、親レジストリと保存済み dispatcher assignment、レビュー進行、dispatcher schedule、掲示板 DB、AutoDream の契約を既存 reader で確認する。掲示板はDBとWALのsignatureを照合して一時コピーを作り、旧schemaなら同じ書き込み経路でコピーを移行して読み取る。続いて各入口の `--help` と queue 完了レコードの自己試験を実行する。`tl-runtime` は verifier を `tl` を通さずに起動するので、verifier が各入口に `tl` と同じ起動を与える。起動 PID は渡さず、世代の directory を共有 lock 付きで開いて `TL_RUNTIME_GENERATION_FD` として渡す。

レビュー進行の検査には、状態照会・続行と同じ [CI撤去前に保存した進行の読み取り規則](../review/README.md#ci撤去前に保存した進行) を適用する。

対応世代は入口表に `board_migration_protocol: 1` を宣言する。Supervisor はその世代の verifier に引数 `--board-migration-protocol 1` を渡す。終了0では `schema_version: 1`・`status: "passed"`・`reason: "passed"` と `checks` のオブジェクトを確認し、対応世代では `checks.board_migration_required` の真偽値も必須とする。

検査に合格した対応世代では、Supervisor は同じプロトコル引数と `--migrate-board` で別プロセスを起動し、共有DBを確認する。検査後に作られたDBも対象になる。実行上限は120秒で、移行できないDBは `held/state_incompatible` になる。運用手順は [共有DBのschema更新](../board/README.md#共有dbのschemaを更新する)を参照。

`board_session_migration: true` の世代は、同じプロトコルで共有stateをv8へ移す。候補検査の `checks.board_session_migration` はコピーでの照合件数を返す。
有効化処理は互換段階を含む有効世代を確認し、旧世代のディレクトリflockと固定user serviceの残存を検査する。
確定時点の所有者索引・親記録・保存済み要約を再照合する。セッション記録は互換世代でも読める形で準備し、親の投影値を保持する。旧CLIによる新しい要約が検証できた場合はセッション記録にも反映する。
SQLiteの確定時の件数はDB内に保存し、`board migration-check` から取得できる。
