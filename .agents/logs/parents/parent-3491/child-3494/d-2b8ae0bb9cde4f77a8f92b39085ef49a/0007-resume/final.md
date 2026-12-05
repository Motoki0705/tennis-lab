[Draft PR #3502](https://github.com/Motoki0705/tennis-lab/pull/3502) に修正を push しました。ブランチは `codex/parent-3491-issue-3494-primary`、HEAD は `bac303900ba03de1c354427400a8c2683544514a` です。再現スクリプト7箇所で、記録時と同じ終端条件 `unconstrained` を明示しました。

- 関連 pytest は43件成功（12.03秒）。CI で失敗した C19 の9件を含みます。
- Python 6本の `--help` と C21 の `bash -n` が成功しました。C21・C23 の実データ再計測は未実施です。
- pre-commit は正常終了しました。今回の差分には Ruff・mypy の対象ファイルがありませんでした。push 前の規約テストは293件成功（335.56秒）です。
- 範囲外の動画バッチテストは手元で1回再実行し、成功しました。結果は PR 本文に残しています。[CI は実行中です。](https://github.com/Motoki0705/tennis-lab/actions/runs/47363028023)

第2段階は、新しい終了原因の参照と #3490 のマージ後に、親の再開指示を受けて両モードの train・val baseline を測ります。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}