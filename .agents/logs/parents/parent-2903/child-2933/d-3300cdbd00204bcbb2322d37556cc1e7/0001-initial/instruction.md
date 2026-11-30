# 担当: #2933 親registryのstoreをRustで実装し、Python実装を置き換える

## 前提として読むもの

- 親issue #2903 の本文（「全体方針・合意事項」と「全体の完了条件」は2026-11-29に改訂済み）。
- 追加合意のコメント: https://github.com/Motoki0705/tennis-lab/issues/2903#issuecomment-7257608383
- 実装計画と、子issueが共有する「契約 v1」: https://github.com/Motoki0705/tennis-lab/issues/2903#issuecomment-7257738991
- 担当の子issueの本文。

`gh issue view` と `gh api repos/Motoki0705/tennis-lab/issues/comments/<id>` で読める。

## 全体の前提

- 構成は Stable Core + Replaceable Components + Immutable Execution。
- 実行途中の引継ぎ（同じPIDでのexecve）、HMR、自動ロールバック、Supervisorの自己修復、汎用のstate移行基盤は作らない。YAGNIを守る。
- 静かなフォールバックを作らない。不正な状態は理由コード付きで明示的に失敗させる。
- 旧経路は同じPRで削除する（.agents/README.md の原則5）。ただし、移行期間のcheckoutからの実行を消すのはC5の担当であり、ほかの子では消さない。
- 契約 v1 を変える必要が出たら、実装を進める前に理由と案を親へ返す（`state: "needs_parent"`）。ほかの子と並行しているため、独断で契約を変えない。

## hostの扱い

- 実ホストの `[local path]`、`[local path]`、systemdのunitの有効化には触れない。導入はC5で親が行う。
- 試験は一時ディレクトリと `TL_RUNTIME_HOME` を使う。
- Rustのtoolchainは `[local path]`（1.95.0）にあり、PATHにない。絶対パスで呼ぶ。crateはofflineのcacheにある。


## 対象と根拠

#2933 の本文（2026-11-30に対象を確定して更新した）を正本とする。計測の詳細は次の2つにある。
- C1の結果: https://github.com/Motoki0705/tennis-lab/issues/2931#issuecomment-7260083530
- PR #2946 の `knowledge/nodes/parent_cli/000001-run-i2931-parent-cli-profile-baseline.md`

要点は次のとおり。
- 並行5親のp95で、親registryのstore（`.agents/ops/parent/state.py` の `Store`）の読込・parse・比較・複製が、書込み系のコマンドのCPU時間の85〜93%を占める。
- 原因は `parent/github.py` の `io_scope()` にある。GitHubへの要求のたびに `Store.unlocked_read()` が、lockを手放す前と取り直した後に全記録（約28 MB）を読んで比べる。
- ユーザーは、Rustによる本質的な高速化を求めている。言語の置換えと読み方の修正を同時に行う。

## 作業の土台（まだmergeされていない先行PRを取り込み済み）

先行するC1〜C3のPRは、正式レビューの途中でまだmergeされていない。worktreeの土台 `3acdf9fac` は、main 764ee65a0 に次の3つのPRの現在のHEADを取り込んだものである。

- PR #2940: `codex/parent-2903-issue-2928-primary` 6905558。Rustのworkspace、`tl`・`tl-runtime`、`generation.json` の `native` のbuild。
- PR #2941: `codex/parent-2903-issue-2929-primary` fff1e4d。`runtime.context.native_binary()`、`entries.json`・`generation.json`。
- PR #2946: `claude/2903-c1-profiling` e3b55f1。metrics v2、`tests/benchmarks/agents_ops/parent_profile.py`。

担当親は、3か所の衝突（`lib/checkout_lock.py` の `run_cli`、`review/progression.py` のimport、`tests/support/agents_ops/checkout_cli.py`）を解消した。また、metrics v2 のe2e試験1件を、Launcherの環境の契約に合わせた。

- 中途半端な `TL_RUNTIME_*` の環境は、`runtime.context` が拒否する。
- そのため、checkoutからの起動では、T0を `[local path]` から得る。

先行PRは、レビューの修正でまだ動く。担当親が「先行PRの更新を取り込め」または「mainを取り込め」と指示したら、そのとおりにする。

## このターンの作業

1. **契約を先に定める。** 言語に依存しない契約を `.agents/ops/native/README.md`（契約 v1 の正本）の章、または近くの文書に書き、契約試験を作る。
   - 入出力: Pythonとの境界の形。方式は任せる。例: 1回のCLIの実行の間だけ動く子プロセスと、標準入出力のJSON行。選んだ理由と、起動・転送の費用の実測をPRに書く。
   - 永続stateのschema: `registry.json`（version 1・2）、`parents/<digest>.json`、移行の扱いは、今のPython実装と同じにする。
   - 理由コード: `registry_json`・`registry_format`・`registry_record_missing`・`registry_mismatch` などは同じにする。
   - 保存: 原子性・fsync・backupの約束は同じにする。
   - lockとFD: `registry.lock` は誰が持つか。`StateDirectory` のFDによる検証（symlink・dir_fd）をどう保つか。
   - 変化の検出の意味: 今は「永続化されたbytesを比べる」約束である。fingerprint（inode・size・mtime_ns・ctime_nsなど）に変えるなら、原子的なrenameで書く前提と、外からの書換えをどう扱うかを明記し、試験する。
   - 契約試験は、同じ入力のfixtureで、旧Python実装とRust版の出力が一致することを、置換えの前に確かめる。置換えの後は、Rust版を契約の期待値で確かめる形で残す。
2. **Rust版を実装する。** `.agents/ops/native/` のworkspaceにcrateを足す（例: `tl-registry`）。
   - 依存はofflineのcacheにあるものだけを使い、`Cargo.lock` を更新する。
   - `generation.json` の `native` に足し、世代の準備でbuildされるようにする。
   - 読込: 重複keyの検査をparserの中で行う。必要な記録だけをparseする。
   - 変化の検出: file単位のfingerprintを使い、`unlocked_read()` で全件を2回読む処理をやめる。
   - 保存: 変更した記録だけをserializeして書く。deepcopyによる差分をやめる。
3. **Pythonを置き換える。** `Store` を、Rustの部品を呼ぶ薄い層にする。
   - `native_binary()` で得た部品がなければ、理由コード付きで明示的に失敗する。Pythonへ切り戻さない。
   - 置き換えたPythonの読込・parse・照合・比較・保存は、同じPRで削除する。
   - `self.data` や `self.parents` を全件のdictとして使う呼出し元（約28か所）は、必要な記録だけを得る形に直す。
   - 意味が変わる箇所（他の親の記録の変化の扱い、同じsessionの重複の検査など）は、今と同じ結果になることを試験で確かめる。
4. **計測する。** C1の `parent_profile.py` で、Baselineと同じ条件で比べる。
   - 条件: c5・遅延50 ms・warm、各15プロセス。c1とc10も可能なら測る。
   - CPU時間・壁時計・lock待ちのp95と、部品別のCPU時間を記録する。
   - Rustそのものの効果を分ける。全件のparseと検証の基本操作を、Python版とRust版で比べた数値も記録する。
   - 長い計測は `parent.local_jobs` で起動し、`waiting`（`kind: "local"`）で宣言して終える。結果を受けたターンで集計する。
   - 開始時と終了時のPSIと負荷を記録する。
   - 結果は knowledge-control skill に従って記録する。C1と同じ `parent_cli` taskにnodeを足す。
5. **受入の目安**（#2933 の本文と同じ）
   - 並行5親のp95のCPU時間: registerは1.2 s以下、delegateは1.5 s以下、review-requestは1.2 s以下。
   - registry部分のCPU時間を90%以上減らす。
   - status・wait-worker・merge-statusを悪化させない。
   - 届かない場合は、理由と追加の手を報告する。
6. **検証して引き渡す。**
   - 検証: `cargo fmt --check`・`cargo clippy -- -D warnings`・`cargo test --locked`、関係するpytest、pre-commit。
   - 全体のpytestは `parent.local_jobs` で起動する。
   - commit・pushし、**draft PR** を作る。先行PRとC5（#2932）のmerge後に、readyにして正式レビューに出す。
   - PR本文は日本語で書き、`Closes #2933` と、受入条件ごとの証拠を書く。

## mergeの順序についての注意

- 世代から起動する前（移行期間のcheckout）は、`native_binary()` は `<checkout>[local path]` を見る。メインcheckoutにはbuildした部品がない。
- そのため、このPRは、C5で入口を世代へ切り替えた後にmergeする。
- 試験と計測では、一時の世代か、`tl --dev` に相当する環境を自分で組み立てて部品を置く。実ホストの `[local path]` には触れない。

## 返すもの

- PR番号と、完全なHEAD。
- 契約の要点（境界の方式、変化の検出の意味、lock・FD）と、契約 v1 から外れた点（あれば）。
- 計測の表: Baselineとの比較と、Rustそのものの効果。
- 削除したPython実装の一覧。
- 衝突の解消のしかた。
- C5と担当親へ伝えるべきこと。
