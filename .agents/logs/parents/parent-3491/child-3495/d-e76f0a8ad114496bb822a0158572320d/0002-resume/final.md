E001 の保留の棚卸しは完了しました。一意性の上限を出すには、**1クリップ1得点を保ったまま、観測を棄却する候補をマスクに含めるか**、親の判断が必要です。

両モードの全28条件で、train 47点の採点と入力ハッシュが baseline と一致しました。独立した規則再生も、全69点の前後スコアで得点台帳と一致しました。

| モード | 得点後スコア | 勝者 A/B | 終了原因 v2 |
| --- | ---: | ---: | ---: |
| `unconstrained` | 28/47 | 34/47 | 25/46 |
| `match_complete` | 30/47 | 34/47 | 25/46 |

無介入の誤確定は両モードとも0件。B5 で局所に残った勝者の確定が DP で失われた例は0件でした。E4 では、対照で確定した A/B 勝者25点のうち19点が局所で保留になり、残る6点は対照から局所で保留でした。 [条件・seed 別の集計](https://github.com/Motoki0705/tennis-lab/blob/adf2d8270acc1776891ade4e1968bc029ee22d0e/outputs/e001/E001-tables.md)

- **clip_015** は、棄却なしの局所候補では2得点に分かれます。1得点として全区間をつなぐ候補は、最初のサーブの観測を棄却します。
- **clip_041** は、参照 v2 のダブルフォルトと C16 の返球観測が衝突します。

現行 DP は棄却付き候補を扱います。今回の棄却なしのマスクでは合法世界が0件となり、両モードで上限と DP との差は判定不能でした。棄却なしの結果を E001 の結論とするか、棄却付き候補を含めた上限を追加計測するか、判断をお願いします。

計測 commit は `007678142239caa6bc98e6c36de884ee2b26539a`、branch は `codex/parent-3491-issue-3495-e001` です。pytest 7件、Ruff、mypy、pre-commit が成功しました。push は上限の扱いの判断待ちです。 [実行コマンド・資源計測・引き継ぎ](https://github.com/Motoki0705/tennis-lab/blob/adf2d8270acc1776891ade4e1968bc029ee22d0e/outputs/e001/E001-evidence.md) · [出力 SHA-256](https://github.com/Motoki0705/tennis-lab/blob/adf2d8270acc1776891ade4e1968bc029ee22d0e/outputs/e001/sha256.txt)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}