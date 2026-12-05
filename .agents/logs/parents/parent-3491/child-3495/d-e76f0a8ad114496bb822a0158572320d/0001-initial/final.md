E001 の診断コードを `codex/parent-3491-issue-3495-e001` の `007678142239caa6bc98e6c36de884ee2b26539a` にコミットしました。追加4件と既存3件のテスト、Ruff、mypy、pre-commit が通りました。[再現手順](https://github.com/Motoki0705/tennis-lab/blob/007678142239caa6bc98e6c36de884ee2b26539a/scripts/analysis/point_confirmation/README.md)

起点の baseline 再計測、無介入での独立再生、B5・E4 の全劣化条件をローカルジョブに投入しました。独立再生は、1クリップ1得点の台帳に沿って、観測を棄却しない局所候補を使います。集計対象は train 47点です。

継続ターンでジョブ結果を受け取り、baseline との一致、上限と DP の差、保留理由の内訳を確認してから push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T000847Z_97f6876ca1cf_e001-baseline","20261205T001745Z_245ce0b1fe38_e001-control","20261205T001745Z_df80b10fe84b_e001-degradation"]}}