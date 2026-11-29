# 担当: #2928 Rustの独立Launcherと更新Supervisor（Stable Core）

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

## このターンの作業

#2928 の受入条件を満たす実装PRを作る。仕様は「契約 v1」に従う。

1. `.agents/ops/native/` にCargo workspaceを作る。
   - crateの構成は任せる。例: 共通library `tl-core`、bin `tl`、bin `tl-runtime`。
   - 依存は最小限にし、offlineのcacheにあるもの（serde、serde_json、clap、anyhow、thiserror、libc／rustix／nix、tempfile など）から選ぶ。`Cargo.lock` をcommitする。
   - `target/` はgitから外す。
2. Launcher `tl` を契約 v1 どおりに実装する。
   - 呼び方3つ、`gc.lock` の共有取得（CLOEXEC）、activeの1回だけの解決、manifestの検査、入口の表、環境の組立て、`execve`。
   - 終了コード78と、理由コード付き1行JSON。
   - Launcherは起動時間が重要なので、重い初期化をしない。起動から `execve` までの時間を計測し、PR本文に書く。
3. `tl-runtime` を実装する。
   - `init`、`status`（JSON）、`update`、`update --recheck`、`pin <id>`、`pin --clear`、`disable`、`enable`、`repair`、`gc`、`install`、`doctor`。
   - `update` は契約 v1 の手順1〜8。nativeのbuild（`generation.json` の `native`）も含める。
   - git操作は `git -C <config.repo_root>` で行い、作業ツリーとローカルmainを変えない。
   - `index.json` と `status.json` の形を決めて、READMEに書く。
   - `disable` は index を退避して、`tl` が理由コード付きで失敗する状態にする。`enable` はその逆。checkoutへ黙って戻る経路は作らない。
   - `install` は、版ごとの実行ファイルを `bin/` に置いてからsymlinkを差し替える。buildの手順もREADMEに書く。
4. 更新周期のsystemd user unit（serviceとtimer）を、既存の `install_units.sh` などの流儀に合わせて定義する。hostでの有効化はしない。
5. CIにRustの段（`cargo fmt --check`、`cargo clippy -- -D warnings`、`cargo test --locked`）を足す。既存の `ci.yml` の構造と、path条件を確かめてから足す。
6. 試験
   - Rustの単体試験と、一時的なbare originを使う結合試験を作る。
   - 世代の元のcommitには、最小の `.agents/ops/runtime/entries.json`・`generation.json`・`verify.py` と、stubのmoduleを置く。C3が本物を並行して作っているので、契約の形だけに依存する。
   - 確かめる場合:
     - 合格・不合格（1）・state非互換（3）・依存不一致（4）・同等（世代を作らない）・nativeのbuildの成否。
     - Launcherの理由コードごとの失敗。
     - activeの原子的な切替と、並行するLauncher。
     - GCが使用中・active・直近2世代を消さないこと。解決からexecまでの競合。
     - `--generation` と `--dev`。
7. `.agents/ops/native/README.md` を契約 v1 の正本の文書にする。Supervisorが動かないときの手動の復旧手順も書く。
8. ローカル検証（cargoの3段と、関係するpytest）とpre-commitを通し、commit・pushして、ready PRを作る。
   - PR本文は日本語で、`Closes #2928` を書く。
   - 受入条件ごとの証拠と、Launcherの起動時間の実測を書く。

## 返すもの

PR番号、完全なHEAD、検証の結果、契約 v1 から外れた点（あれば）、C3とC5へ伝えるべきこと。PR CIの完了を待たずに `state: "done"` を返す。
