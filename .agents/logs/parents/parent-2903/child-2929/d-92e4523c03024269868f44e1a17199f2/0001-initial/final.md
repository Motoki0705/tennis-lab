#2929 を実装し、[PR #2941](https://github.com/Motoki0705/tennis-lab/pull/2941) を ready で作成しました。CI は起動済みです。

- ブランチ `codex/parent-2903-issue-2929-primary`
- 完全 HEAD `ecc8ab2dad00ee65716b31cc73207706518ac641`

Git archive から全48入口の `--help` が動き、別の呼出元 repo からでも `TL_REPO_ROOT` の repo を読み書きすることを確認しました。新規22件、旧 checkout の回帰試験、pre-commit が通過しています。

`verify` は終了コード 0・1・3・4 を検証済みです。依存を揃えた一時環境では **20.952秒で合格**しました。現共有 `.venv` はコミット済みの `uv.lock` と9件の差があり、終了4を返しました。有効化前に依存を揃える必要があります。

- **C2** は `.agents/ops/runtime/entries.json` と `generation.json` を参照します。`verify` は親レジストリ、レビュー進行、dispatcher schedule、掲示板 DB、AutoDream の state を読み取ります。
- **C5** は `child_command()` と `active_changed()` を使えます。世代起動では checkout の寿命 lock を省き、移行期間の直接起動では既存の lock を使います。親CLIの `runtime.pending` は `status.json` が未作成なら `null` です。Rust Launcher との通し実行と実ホスト導入は後続の確認項目です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}