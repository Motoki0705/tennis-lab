# Python 運用 runtime

[契約 v1](https://github.com/Motoki0705/tennis-lab/issues/2903#issuecomment-7257738991) に従い、`runtime.context` は `TL_RUNTIME_ROOT` を実行コード、`TL_REPO_ROOT` を Git 操作の基点に使う。呼出元 cwd は相対入力ファイルの解決に使える。

入口は `tl <entry>` か明示した開発起動（`tl --dev <tree> <entry>`、または `tl` のない GitHub Actions で checkout を3変数に指定した環境）だけで動く。各入口は運用処理の前に `runtime.entry.require()` を呼び、Launcher の変数がない起動を終了78と stderr の1行 JSON `{"error":"runtime_launch_refused","code":"runtime_launcher_required",…}` で拒否する。checkout からの暗黙の実行はない。例外は training queue が単体で配る `lib/d_capacity.py` だけ。

入口のファイルは、パスを指定した起動（`python .agents/ops/git_sync/__main__.py`）を、最初の文で `__spec__ is None` から見分け、何も import せずに同じ終了78と `runtime_launcher_required` の JSON で拒否する。`tl` は `-m` で起動するので `__spec__` がある。例外は agy の PreToolUse hook（`lib/agy_hook.py`）で、hook を書いた tree のファイルを `python -I -B` でパスから起動する検査の子なので、この拒否を持たない。

Launcher 経由では `TL_RUNTIME_ROOT`・`TL_REPO_ROOT`・`TL_RUNTIME_HOME` が必須。世代 ID と source SHA の両方があるときは世代、両方がないときは明示開発モードになる。必須項目が欠けている場合や `runtime` が `TL_RUNTIME_ROOT` の外から読み込まれた場合は `runtime_environment_invalid` を返す。
`require()` は Launcher の変数が自分の起動のものかも確かめる。`TL_RUNTIME_LAUNCH_PID` が自分の PID と違えば、別のプロセスから受け継いだ変数で直接起動されたので `runtime_environment_inherited` で拒否する。世代起動では、`TL_RUNTIME_GENERATION_FD` が開いていて、その世代のディレクトリを指すことも求める（無い・閉じた・別の場所は `runtime_environment_invalid`）。Launcher の変数を持つプロセスがほかのツール（agy など）を起動するときは `checkout_environment()` で変数を外し、呼出元の `PYTHONPATH` を戻す。

- [entries.json](entries.json) に `tl` の入口と Python module を登録する。`<source_root>/.agents/ops` または `<source_root>` から実体の `.py` か package の `__main__.py` を解決できるようにする。`--help` は外部操作の前に完了する。
- [generation.json](generation.json) に archive の対象を列挙する。prompt、schema、設定などの実行資産は世代のパスから読む。
- `child_command(entry, *args)` は同じ世代 ID または `--dev` ソースを指定する。直接起動は `run()`・`popen()` を使い、既存の `pass_fds` に `TL_RUNTIME_GENERATION_FD` を加える。変数がない世代では、指定した ID の共有 flock を子の Launcher が取得する。変数が不正なら `runtime_environment_invalid` で起動を拒否する。
- systemd の transient unit にはコマンドの `argv` を渡し、`UnsetEnvironment` に `TL_RUNTIME_GENERATION_FD` を指定する。その世代が回収済みなら Launcher が終了78を返す。常駐処理は処理の区切りで `active_changed()` を呼べる。
- worker や任意のローカルコマンドには `checkout_environment()` で Launcher の変数を取り除いた環境を渡す。worker の Python は割り当てられた worktree から動く。
- `caller_pythonpath()` は `tl` を呼んだプロセス自身の `PYTHONPATH` を返す。呼出元が指定した信頼する adapter は、起動したソースの後ろにこのパスを足して import する。
- 常駐 service は [resident.py](resident.py) を使う。`handover_due(entry)` は処理の区切りで `active` を一度読み、別の世代なら journal へ `runtime_handover` を出して真を返す。呼出側は次の仕事を受け付けずに終了0し、unit の `Restart=always` が新しい世代で起動し直す。`single_owner(path)` は寿命の間だけ非待機の排他 flock を持つ。event loop の service は `Watcher` が別スレッドで確かめ、停止関数で受付を止める。開発起動は入れ替わらない。

## 候補の検査

`python -P -m runtime.verify --json` は候補の起動環境で実行する。

| 終了値 | Supervisor の扱い |
|---|---|
| 0 | 合格 |
| 1 | `rejected/verification_failed`（入口・コード・検査自体の異常） |
| 4 | `held/dependency_mismatch`（共有 Python 環境と依存の不一致） |

依存検査は Python の版と、`dependencies.py` に列挙した運用依存および現在の環境で有効な推移依存の版を、候補の `uv.lock` と照合する。運用モジュールが依存を追加したときはこの列挙も見直す。

候補では各入口の `--help` と training queue の記録解釈を検査する。担当名簿・掲示板は検査や移行の対象外。旧世代の切替に必要なプロトコルだけを Stable Core に保持する。
