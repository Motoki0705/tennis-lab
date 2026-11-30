# #2933: C5 の merge を取り込み、統合した HEAD で再検証して ready にする

担当親からの続きの指示です。C5（PR #2950、#2932）は main に merge されました（merge commit `f4fe92dca0b6f77cccde0358a8b45d2a9e34177a`）。C6 の実装 PR #2951 を、この main に統合してください。統合した HEAD で検証し、ready PR にしてください。

## 前回のターンで受け取ったもの
- 実装 PR #2951 の HEAD は 504513743、記録 PR #2969 の HEAD は 175219701。
- 書込みの3コマンドが、#2933 の目標（CPU p95、registry CPU の削減率）を満たした。測った条件は c5・50 ms・warm で、同じ `.venv` で比べた。
- C5 の当時の版と試しに merge すると、12 ファイルが衝突した。

## このターンの作業
1. `origin/main`（f4fe92dca 以降）を branch に merge する。衝突は、C5 で決まった形に合わせて解く。
   - 旧い仕組みを戻さない。次のものは C5 で撤去された。
     - checkout の寿命 lock（`checkout_lock.py`、`.git/ops-code.lock`、`checkout_jobs_running`）
     - git-sync の延期
     - `checkout_job.py`
   - 入口は C5 の形にそろえる。
     - 入口の先頭で、ファイル指定の起動を終了78で拒否する。
     - `runtime.entry.require()` / `run(...)` を使う。
     - 継承した環境での起動の拒否（`TL_RUNTIME_LAUNCH_PID`、`require_own_launch`）を保つ。
     - 子の起動は `child_command()` を使う。
   - C6 の registry の lock・FD の管理は、C5 の後の lock の構成（`registry.lock`、`operation-*.lock`、`ownership.lock`）と矛盾しないようにする。
   - 解いた衝突は、ファイルごとに「どちらを採り、何を合わせたか」を報告に書く。
2. 世代で `tl-registry` が使えることを、実際の `tl-runtime` で確かめる。
   - C5 の `tl-runtime` は、候補の世代を準備するときに、`.native/bin` の native component を build する。bytecode の事前生成も行い、manifest に `preparation` を書く。
   - 統合した branch の `tl-runtime` を、一時 dir に build する。独立した RUNTIME_HOME と一時 bare origin で、次を確かめる。
     - `update` で世代が passed になる。
     - その世代に `.native/bin/tl-registry` がある。
     - `tl` で起動した親CLIの書込みコマンド（register など）が、Rust の経路で動く。
     - `tl-registry` が欠けた世代では、検査が失敗するか、`native_binary_unavailable` で止まる。静かに Python へ戻らないこと。
   - ホストの本番の RUNTIME_HOME（`[local path]`）と systemd には触らない。
3. 統合した HEAD で、性能を短く測り直す。
   - 書込みの3コマンドを、前回と同じ条件で、main（f4fe92dca）を baseline にして対で比べる。条件は c5・50 ms・warm、同じ `.venv`。
   - 目標を満たすことを確かめる。目標は CPU p95 が register 1.2 秒以下、delegate 1.5 秒以下、review-request 1.2 秒以下で、registry CPU の削減が 90% 以上である。
   - C5 で ops-code.lock の共有が無くなったので、lock 待ちと壁時計の値は変わりうる。
   - 長い計測は、前回と同じく `parent.local_jobs` で起動し、`waiting`（`kind: "local"`）で宣言する。
   - 数値が前回の記録と大きく違うときは、記録 PR #2969 を更新する。knowledge-control の規則に従う。
4. 試験を通す。
   - 衝突したファイルと C6 で変えたファイルの試験、`test_parent_registry_contract.py`、C5 の入口の試験を通す。C5 の入口の試験は `test_runtime_entry_scan.py`、`test_runtime_generation.py`、`test_ops_legacy.py`。
   - そのうえで `tests/e2e/agents_ops` 全体を手元で通す（`-n` は 6 以下）。
   - Rust の fmt・clippy（`-D warnings`）・test を通す。
   - pre-commit を通す。
5. push し、PR #2951 の本文を統合後の内容に更新する（日本語）。その後に `gh pr ready 2951` を実行する。

## 守ること
- 共有 `.venv` を `uv sync` しない。ホストの runtime・systemd・メイン checkout を変えない（担当親が移行の作業をしている）。
- 親CLI を使うときは、`tl parent ...` を使う。ホストの main の世代はすでに C5 である。
- PR CI の完了は待たずに `state: "done"` を返してよい。計測を待つときは `waiting` を返す。

## 返すもの
- 完全な HEAD と、PR #2951 が ready になったこと。
- 衝突の解き方の一覧。
- 世代の e2e の結果。
- 統合した HEAD の計測の表（baseline と candidate、CPU p95、registry CPU の削減、壁時計 p95、lock 待ち p95）。
- 試験の結果と、残る制約。
