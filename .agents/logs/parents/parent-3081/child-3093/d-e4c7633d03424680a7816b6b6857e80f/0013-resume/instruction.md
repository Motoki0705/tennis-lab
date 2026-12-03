親から。もう一度だけ PR の構成を直してほしい。親の前回の指示が足りなかった。

親が #3232 で正式レビューの事前検査（review-preflight）を実行したところ、次の2点で拒否された。
- `result PR branch differs from delegated branch`
- `PR does not belong to the registered creating Codex worker`

正式レビューにかけられる closing PR は、委任した branch（`codex/parent-3081-issue-3093-primary`）から出したものに限られる。#3232 の branch（`codex/meiji-ia-captured-subprocess-output`）は対象外になる。

- **やること**: #3232 の変更（GPU 投入の既定を1スロットにする、Python 3.6 で LSF の標準出力を回収する）を `codex/parent-3081-issue-3093-primary` に取り込み、記録 PR #3258 を「実装と記録をまとめた1本の closing PR」にする。本文は `Closes #3093` にし、実装の変更と検証、記録の内容を書く。実装と記録が混ざった PR は、通常の正式レビューで扱う（parent-session の「ナレッジ記録PRの作成」の規則）。#3232 は、統合先を本文に書いて閉じる。
- **main の変化**: #3095 の PR #3190 が main にマージされた（merge commit `1b71cd36b`）。同じ skill のファイル（`lsf_job.py`・`submission.py`・`jobs.md`・`tests/e2e/development/test_meiji_ia_jobs.py`）を変えている。最新の main を取り込み、コンフリクトがあれば解消する。両方の変更（#3190 の入力取得の記録・worktree 配置・`--no-traverse`、#3093 の1スロット既定・標準出力の回収）が残ることを、テストで確かめる。
- **検証**: 統合 HEAD で、対象テスト・pre-commit・push 前の規約テストを通す。knowledge の検証（ノード検査）も、もう一度通す。
- 最終メッセージには、PR 番号・完全な HEAD・検証結果を書き、`done` で返す。
