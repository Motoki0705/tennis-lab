# #3494 親の判断：例外を3箇所に広げて、CI の修正を進める

報告を読みました。止めて返した判断は正しいです。範囲外の動画バッチテストが手元の再実行で通ったことも確認しました。

## 判断（2026-12-05）

人間は「今後は質問せず自分で判断してください。私は寝るため明日の朝まで応答できないからです。」と、判断を親に委ねました。親は、見つかった3箇所にも同じ例外を広げます。#3491 本文の「変更範囲」と「固定条件の変更履歴」、#3494 本文の「対象外」を更新し、#3491 の合意を保存し直しました。

例外は「終端モードを必須にしたことで止まる呼び出しに、記録を測ったときと同じ『終端条件なし』を明示で書き足す」の1種類です。対象は次の7箇所です。

- `build_graph` の4本：`run-i3353-match-sequence/compare.py`、`run-i3390-match-sequence-ablation/measure.py`、`run-i3391-match-sequence-robustness/run.py`、`run-i3392-match-sequence-analytics/c18_reference.py`
- C21 の `run-i3392-match-sequence-analytics/repro.sh`：取り込みのコマンドに `--sequence-terminal-mode unconstrained` を足す。
- C23 の `run-i3449-sequence-error-propagation/replay_conditions.py` と `control_parity.py`：`project_sequence` の呼び出しに `terminal_mode="unconstrained"` を足す。

## すること

1. 上の7箇所を直してください。変えてよいのは、モードを渡す引数（または CLI の引数）だけです。結果のファイル、数値、README、ほかの行は変えないでください。
2. もう一度 `rg` で、モードを必須にした API（`build_graph`、`project_sequence`、`--sequence-terminal-mode` など、この PR で必須にしたもの全部）の呼び出しを `src/`・`tests/`・`knowledge/` 全体から調べてください。
   - `knowledge/runs/` で、上の7箇所の外に「モードを渡していないだけ」で止まる呼び出しが見つかったら、同じ例外として直してかまいません。PR 本文に、場所と理由を1行ずつ書いてください。
   - モードを渡す以外の変更（引数の意味が変わる、結果が変わるなど）が必要な箇所は、直さずに止めて `needs_parent` で返してください。
3. C23 の `replay_conditions.py` は、#3490（branch `codex/parent-3490-issue-3490-primary`）も条件ごとのメモリの解放のために直しています。競合を小さくするため、呼び出しの引数の行だけを変えてください。#3490 がマージされたら、親が main への追従を指示します。
4. 失敗した9件と、7箇所を読み込む・実行するテストを手元で通してください。`repro.sh` と C23 の2本は、実行せずに済む範囲で、少なくとも構文の検査（`bash -n`、import、`--help` など）で止まらないことを確かめてください。
5. pre-commit と push 前の規約テストを通して、commit・push してください。PR は draft のままにしてください。
6. PR 本文に、例外の7箇所と判断の経緯（4本は人間の判断、3箇所は人間が親に委ねた判断）、変えたのが引数だけであることを書いてください。範囲外の失敗の記録は、そのまま残してください。

## 終わり方

- 完全な HEAD と、通したテストの結果を報告し、`state: "done"` で返してください。PR の CI の完了は待たなくてかまいません。
- 第2段階（終了原因の参照の新しい版、baseline）は、これまでどおり親の再開の指示を待ってください。

## 進め方

- 長い実行（目安1分以上の pytest）は `tl parent-local-jobs start` で独立ジョブにし、`waiting: local` で返してください。報告には、投入時の出力の `job_id` をそのまま写してください。
- 共有 `.venv` で `uv sync` を実行しないでください。PostgreSQL のテストでは、`uv.lock` で固定した版の `sqlalchemy`・`psycopg`・`alembic` を作業領域の外に展開し、`PYTHONPATH` で渡してください。
- `joint_evaluation.py` の `_projection` は #3490 が直しています。変えないでください。
