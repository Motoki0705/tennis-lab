# PR #2941 正式レビュー（1回目）の指摘への対応

正式レビュー（run parent-2903-9d3068c09337433d84b7f73513f1e4a0）で、mergeを止める指摘が7件出た。担当親は7件すべてを採用する。

指摘の全文は次のコマンドで読める。
`PYTHONPATH=.agents/ops .venv/bin/python -m parent --parent 2903 merge-status --run-id parent-2903-9d3068c09337433d84b7f73513f1e4a0`
（メインcheckoutで実行する。出力の `review.result.major`。）

各指摘には、修正前に失敗し、修正後に通る回帰試験を付ける。

## 1. cleanupのGit操作が `TL_REPO_ROOT` 以外に向く

対象のrepoを明示して呼ぶGitの補助関数は、呼出し元から引き継いだGitの場所を指す環境変数を外して実行する。

- 外す変数の例: `GIT_DIR`、`GIT_WORK_TREE`、`GIT_INDEX_FILE`、`GIT_OBJECT_DIRECTORY`、`GIT_ALTERNATE_OBJECT_DIRECTORIES`、`GIT_COMMON_DIR`、`GIT_NAMESPACE`。
- `.agents/ops` の中で同じ形の補助関数があれば、共通の部品にまとめる。
- `cleanup apply-auto` の経路を含めて試験する。

## 2. 世代からの操作で、別のcheckoutの運用コードが実行される

- `ops install` などが呼ぶシェル実装（`install_units.sh` など）は、コードの位置（`code_root`）から実行する。作業対象のrepoからは実行しない。
- 共通runner（`agent_runtime_impl.py`）がAIエージェントを起動するときは、`TL_RUNTIME_*` と `TL_REPO_ROOT` をエージェントの環境から外す。Launcherが設定したPYTHONPATHも、`TL_RUNTIME_CALLER_PYTHONPATH` の値に戻すか外す。
  - workerがworktreeで動かすPythonは、移行期間のcheckoutの形で動くべきである。
- `runtime.context` に検査を足す。世代の形（または開発の形）なのに、`runtime` パッケージ自身の `__file__` が `TL_RUNTIME_ROOT` の外にあれば、`runtime_environment_invalid` で明示的に失敗する。これは、世代の環境を受け継いだまま別の場所のコードが動く場合を検出するためである。
- 両方の経路で、読み込まれるコードの位置を試験で確かめる。

## 3. 世代起動に必須の環境が欠けても処理を続ける

PR #2940 のLauncherは、次の環境を作る（`core/src/process.rs`）。
- 常に `TL_RUNTIME_ROOT`、`TL_REPO_ROOT`、`TL_RUNTIME_HOME` を設定する。
- 世代の起動では、`TL_RUNTIME_GENERATION` と `TL_RUNTIME_SOURCE_SHA` を両方設定する。
- `--dev` では、この2つを両方外す。

`current()` は、これに合わせて判定する。
- Launcherの変数が1つでもあれば、`TL_RUNTIME_ROOT`・`TL_REPO_ROOT`・`TL_RUNTIME_HOME` を必須にする。
- 世代IDとSHAが両方あれば世代の形、両方なければ開発の形にする。片方だけなら `runtime_environment_invalid` にする。
- 既存の単体試験のうち、世代IDだけを除いた状態を開発の形として固定しているものは直す。

## 4. 実際に使うPillowが依存の照合から漏れている

- Pillowを照合の対象に加える。
- 再発を防ぐ試験を足す。`.agents/ops` の全moduleの import（関数の中の遅延importを含む）をASTで集め、標準ライブラリでも運用コード自身でもないtop-levelの名前が、すべて `OPS_DISTRIBUTIONS`（または、その推移的な依存）の配布物に対応することを確かめる。
  - importの名前と配布物の名前の対応は、`importlib.metadata.packages_distributions()` などで求める。
  - 対応が取れない名前は、試験の失敗にする。

## 5. 実行できないレビュー進行のstateが候補の検査を通る

- 候補の検査は、実行側（controller・`LiveBackend` など）が使う必須の項目と型を、読取専用の共通の検査で確かめる。できれば実行側と同じ関数を使う。
- 型の不一致（`review` が配列など）を含めて、例外を `state_incompatible`（終了3）として扱う。
- 同じ不正なstateを、候補の検査と実行側の両方が拒否することを試験する。
- ほかの検査対象のstate（親のregistry、dispatcherのschedule、掲示板のDB、AutoDream）にも同じ穴がないか確かめ、あれば同じ方針で直す。

## 6. 静的な検査が、通常のパスの書き方によるrepoの推測を見逃す

パターンを足していく方式をやめ、許可する形だけを列挙する方式（deny by default）にする。

- `.agents/ops` の中で `__file__` を使えるのは、同じディレクトリのコードの資産を指す形（`Path(__file__).parent / "<名前>"`、`Path(__file__).with_name(...)` など、上の階層へ上らないもの）だけにする。
- `runtime/context.py` の移行期間の1か所は、明示した例外にする。
- 上の階層へ上る形は、添字が変数であっても、`..` を含む `joinpath` でも、`resolve().parent.parent` でも、すべて違反にする。
- 指摘の2つの式を、違反として試験に加える。

## 7. cleanupの既存の回帰試験が、新しいimportの構成で起動しない

- 既存のfixture（`tests/e2e/agents_ops/test_cleanup.py` の `_import_cleanup()` など）を、`cleanup.cleanup` と `cleanup.inventory` のパッケージの構成に合わせる。
- 既存の検査（削除直前の再照合、worktreeのHEADの保護）を、弱めずに維持する。
- ほかにも、新しいpackage化で起動しなくなった既存の試験がないか、関係するe2eとunitの試験を実際に実行して確かめる。

## 引き渡し

関係する試験とpre-commitを通し、同じbranchへcommit・pushする。全体のpytestが長い場合は、`parent.local_jobs` で起動して `kind: "local"` で宣言してよい。

PR本文の検証の節と、受入条件ごとの証拠を新しいHEADで更新する。

報告には次を書く。
- 指摘ごとの対応と、回帰試験の名前。
- 完全な新しいHEAD。

PR CIの完了を待たずに `state: "done"` を返す。
