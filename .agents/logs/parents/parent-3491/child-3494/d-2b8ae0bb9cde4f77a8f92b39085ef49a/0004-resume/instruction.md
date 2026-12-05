# #3494 親の判断：PR #3502 の CI の失敗を直す（第1段階の続き）

第1段階の報告を読みました。C18 の採点の一致（5/69、46/69、35/62、8/9）と、C23 の劣化入力の12条件の一致、モードを指定しないと失敗する作りは確認しました。

PR #3502 の CI（run 47311735734）の `CPU tests (7)` で、10件が失敗しました。

- 9件：`tests/integration/tennis_scene/test_annotated_sequence.py::test_ablation_keeps_references_out_of_player_and_graph_inference` の全パラメータ。`TypeError: build_graph() missing 1 required keyword-only argument: 'terminal_mode'`。
  - 原因：C19 の再現スクリプト `knowledge/runs/run-i3390-match-sequence-ablation/measure.py` が、`build_graph` をモードなしで呼んでいます。
- 1件：`tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure2-False]`。一時ファイル `.writing-*` が消えたことによる `FileNotFoundError` で、本件の変更と関係がありません。

## 人間の判断（2026-12-04）

「モードに既定値を置かない」と「固定記録（`knowledge/runs/` の C18〜C23）は変えない」の衝突について、人間は「4本の呼び出しだけ直す（推奨）」を選びました。#3491 本文の「変更範囲」と #3494 本文の「対象外」に例外を書き足し、#3491 の合意を保存し直しました。

## すること

1. 次の4本の `build_graph` の呼び出しに、`terminal_mode="unconstrained"` を明示で書き足してください。記録を測ったときと同じ「終端条件なし」です。
   - `knowledge/runs/run-i3353-match-sequence/compare.py`
   - `knowledge/runs/run-i3390-match-sequence-ablation/measure.py`
   - `knowledge/runs/run-i3391-match-sequence-robustness/run.py`
   - `knowledge/runs/run-i3392-match-sequence-analytics/c18_reference.py`
   - 変えてよいのは、この4本の `build_graph` の呼び出しの引数だけです。結果のファイル、数値、README、ほかの行は変えないでください。
2. ほかに、この PR で必須にした引数や変えた API を、モードなしで呼んでいる箇所がないかを確かめてください。
   - `src/`・`tests/`・`knowledge/runs/`（C18〜C23 と、それ以外の run も）を `rg` で調べてください。
   - `src/` と `tests/` の呼び出しは直してかまいません。
   - `knowledge/runs/` で上の4本の外に直す必要がある箇所が見つかったら、直さずに止めて、場所と理由を `needs_parent` で返してください。例外は上の4本だけです。
3. 失敗した9件と、4本を読み込む・実行するテスト（`rg` で `knowledge/runs` の該当ディレクトリを参照するテストを探してください）を手元で通してください。
4. `test_video_batch.py` の1件は直さないでください。手元で1回だけ再実行して、結果を PR 本文の「範囲外の失敗」に書いてください。
5. pre-commit と push 前の規約テストを通して、commit・push してください。PR は draft のままにしてください。
6. PR 本文に、次を書き足してください。
   - 4本への例外（人間の判断と、#3491 の「変更範囲」への追記）と、変えたのが呼び出しの引数だけであること。
   - 範囲外の失敗1件の内容と、手元での再実行の結果。

## 終わり方

- 完全な HEAD と、通したテストの結果を報告し、`state: "done"` で返してください。PR の CI の完了は待たなくてかまいません。親が確認します。
- 第2段階（終了原因の参照の新しい版、baseline）は、これまでどおり親の再開の指示を待ってください。

## 進め方

- 長い実行（目安1分以上の pytest）は `tl parent-local-jobs start` で独立ジョブにし、`waiting: local` で返してください。報告には、投入時の出力の `job_id` をそのまま写してください。
- 共有 `.venv` で `uv sync` を実行しないでください。PostgreSQL のテストでは、`uv.lock` で固定した版の `sqlalchemy`・`psycopg`・`alembic` を作業領域の外に展開し、`PYTHONPATH` で渡してください。
- `joint_evaluation.py` の `_projection` は #3490 が直しています。変えないでください。
