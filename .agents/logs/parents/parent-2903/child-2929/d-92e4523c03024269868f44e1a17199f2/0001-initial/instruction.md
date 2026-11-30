# 担当: #2929 運用コードの置き場所と作業対象のrepoを分け、世代から実行できるようにする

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

#2929 の受入条件を満たす実装PRを作る。仕様は「契約 v1」と「Python側の約束」に従う。C2（#2928）がRustのLauncherとSupervisorを並行して作っている。Launcherが作る環境は契約 v1 に書いてあるので、Pythonの試験ではそれと同じ環境を自分で組み立てる。

1. 棚卸し
   - `run_cli` を使う全入口と、`-m` でなくscriptとして起動される入口を洗い出す。
   - `.agents/ops` の中で `__file__` からpathを得ている箇所を、「作業対象のrepo」と「コードの資産」に分類する。
   - 結果はPR本文に書く。
2. `.agents/ops/runtime/` パッケージを作る。
   - `context`: コードの位置、作業対象のrepo、世代のID、`RUNTIME_HOME`、起動の形（世代・開発・移行期間のcheckout）、`native_binary(name)`。
     - 世代の形なのに `TL_REPO_ROOT` などが欠けていたら、明示的に失敗する。
   - 補助プロセスの起動コマンドの組立て（世代では `tl --generation <id> <entry>`）と、常駐サービス向けの「activeが変わったか」の確認。
   - `entries.json`（全入口）と `generation.json`（世代に書き出すpath。`src/utils` のimportに要る `__init__.py` を忘れない）。scriptとして起動される入口は、moduleとして起動できる形に揃えて表に載せる。
   - `verify`（`python -P -m runtime.verify --json`）:
     - 全入口のimportとparserの構築。
     - 実stateの読取専用での契約の照合。非互換なら終了3。stateには書き込まない。
     - 共有.venvと候補の依存の照合。不一致なら終了4。共有.venvを書き換えない。照合の方法（uv.lockと導入済みの版の比較など）は任せるが、根拠をPRに書く。
     - 小さな自己試験。
     - 結果はJSON。全体は120秒より十分短く終えること。実測をPRに書く。
3. `__file__` から作業対象のrepoのrootを推測している箇所を、`runtime.context` へ置き換える。
   - prompt・schemaなどのコードの資産は、コードの位置から読む。
   - 新しく推測する箇所を拒否する検査（静的な試験など）を足す。
4. `run_cli`: `TL_RUNTIME_GENERATION` があるときは、メインcheckoutの寿命lock（`ops-code.lock`）を取らない。移行期間のcheckoutからの実行は今と同じにする。lockの撤去そのものはC5が行う。
5. 親CLIのJSON応答に `runtime` キー（世代、source_sha、`status.json` の `pending`。checkoutでは起動の形）を付ける。`status.json` がない場合の扱いも明示する。
6. 試験
   - `git archive` で、`generation.json` のpathを一時ディレクトリへ書き出す。作業対象のrepoは別の一時repoにする。
   - 契約 v1 の環境で、全入口の `--help` と、代表的な操作（親CLIのstatusなど、fake GitHubを使うもの）を動かす結合試験を作る。
   - verifyの各終了コード、context の各形、補助プロセスのコマンド、activeの変化の確認の試験。
   - 全体のpytestが長い場合は `parent.local_jobs` で起動する（workerの共通指示に従う）。
7. ローカル検証とpre-commitを通し、commit・pushして、ready PRを作る。
   - PR本文は日本語で、`Closes #2929` を書く。
   - 受入条件ごとの証拠と、棚卸しの結果を書く。

## 返すもの

PR番号、完全なHEAD、検証の結果、契約 v1 から外れた点（あれば）、C2とC5へ伝えるべきこと（入口の表の名前、verifyが読むstate、移行期間の振る舞い）。PR CIの完了を待たずに `state: "done"` を返す。
