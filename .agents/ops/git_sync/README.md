# メインcheckoutの定期更新

メインcheckoutの `main` だけを、fetchで取得した `origin/main` のcommitへfast-forwardする。
30分ごとのsystemd user timerから実行する。作業用worktreeのpull/rebase、依存環境の同期、
submodule checkoutの同期は行わない。Git共通ディレクトリが異なるlinked worktreeからの更新は拒否する。

## 導入と操作

merge後、メインcheckoutから [spin ops](../ops_control/README.md) を使う。

```bash
spin ops install --dry-run
spin ops install
spin ops status git-sync
spin ops run git-sync
spin ops on git-sync
spin ops logs git-sync --lines 100
spin ops off git-sync
```

`install` はリンク更新とdaemon-reloadだけ。`on` はtimerの永続有効化と即時起動、`run` は
timerの有効化を変えずoneshotだけを実行する。毎時00分・30分（Asia/Tokyo）、精度1秒、
ランダム遅延なし、取り逃した回は次回起動時に1回実行する。`off` はtimerと実行中の更新を停止する。

運用コードは [runtime世代](../native/README.md) から実行するため、checkoutの更新は実行中のjobや
常駐serviceを待たず、停止もしない。見送るのはcheckout自身のGit状態が更新を許さない場合だけ。
unit導入・有効化・実ホスト検証は通常のmerge後の運用手順で行う。

手動実行の入口は次のとおり。`--repo` はmainがcheckoutされたメインcheckoutそのものを指定する。

```bash
tl git-sync --repo "$HOME/projects/tennis-lab"
```

## 更新の契約

呼出し専用の一時refへ `fetch --no-recurse-submodules` し、取得したobject IDを固定する。
`FETCH_HEAD` や `origin/main` が別のfetchで動いても、その固定IDだけで祖先判定と
`merge --ff-only --no-autostash --no-overwrite-ignore` を実行する。一時refは終了時に削除する。
fetch・ref削除を含むGit hookとrecursive submodule更新は無効にする。

以下は `outcome: skipped` と理由を記録し、終了コード75で更新を見送る。自動stash/reset/rebaseは行わない。

| reason | 更新を見送る条件 |
|---|---|
| `not_main_checkout` | linked worktree、または指定先がrepo rootではない |
| `non_main_branch` | main以外、またはdetached HEAD |
| `tracked_changes` | indexまたは通常の追跡ファイルに変更がある。staged gitlink変更も含む |
| `git_operation_in_progress` | merge、rebase/am、cherry-pick/revert、sequencer、bisect、index/HEAD/main refのlock |
| `index_flags` | assume-unchanged/skip-worktreeが変更を隠し得る |
| `diverged` / `local_ahead` | 固定した更新先へfast-forwardできない |
| `untracked_collision` | 未追跡・ignoredファイル/ディレクトリ/symlinkが更新先と衝突する |
| `protected_path_change` | `.venv` または `.claude/worktrees/` を更新先が変更する |
| `submodule_layout_change` | gitlinkの追加・削除・通常ファイルとの変換。checkout保護のため手動確認が必要 |
| `head_changed_during_preflight` | fetchの間にHEADが変わった |

未追跡の `data/` 等は、更新先と衝突しなければ保持する。ignoredも衝突検査に含め、
Git自身にもignored上書きを拒否させる。作業用worktree・共有 `.venv`・submoduleの実体は変更しない。
submoduleの作業checkoutは固定版より遅れたままでもよい。依存定義の変更は `dependency_changes`、
gitlinkの前後の固定版は `submodule_changes` に記録する。依存同期・submodule更新は人間が別途判断する。

## 状態・中断・ログ

`${XDG_STATE_HOME:-~/.local/state}/tennis-lab-agents/git-sync/` に保存する。

- `status.json`: 最終結果。`spin ops status git-sync` の `last_run` に同じJSONを表示する。
  `outcome`、`reason`、開始/終了時刻、更新前後と取得commit、依存/gitlink差分、拒否の詳細を含む。
  `skip_streak` は同じcheckoutで連続する `skipped` の回数、最初の見送りからの経過秒、通知の状態を示す。
  更新・変更なし・失敗の結果で連続回数をリセットする。
- `runs.jsonl`: 取得、更新、終了のイベント。systemd journalにも同じ内容を出力する。

終了コードは0（updated/unchanged）、75（明示的なskip）、2（failed）。unitの `SuccessExitStatus=75` により
見送りをsystemdのfailedにしない。`spin ops status git-sync` は終了status 75を `last_outcome=skipped` と表示し、
生の `active_state`・`last_result`・終了statusは保持する。停止signalによる中断は `failed` として記録する。
更新は `merge --ff-only` の1操作で、途中で中断した場合も次回のpreflightが追跡ファイルとGit操作を再検査する。

### 連続見送りの通知

連続3回の見送りで `consecutive_skips` をsystemd journalと `runs.jsonl` に記録し、
[共通Windows通知](../d_capacity/README.md) でWindows Terminalの通知先へ送る。
30分の定期周期だけなら、初回から約1時間で通知する。通知には回数・経過時間・直近の理由を含める。
送信前の状態は `pending` で保存し、しきい値到達をjournalへ記録してから、通知の呼出直前に `uncertain` を保存する。
送信前に中断した場合や未送信を確認できた場合は、次の見送りで再試行する。
送信済みまたは送信結果不明の場合は、その連続見送りの間は1回の送信試行で終える。
送信結果はjournalと `skip_streak.notification` に残す。

## 検証

```bash
.venv/bin/python -m pytest -n 2 tests/e2e/agents_ops/test_git_sync.py \
  tests/unit/agents_ops/test_git_sync_skip_notice.py tests/e2e/agents_ops/test_ops_control.py
```

bare originとclone、一時worktree・実submoduleで検証する。
実ホストのunit・メインcheckout・ほかの作業worktreeは変更しない。
