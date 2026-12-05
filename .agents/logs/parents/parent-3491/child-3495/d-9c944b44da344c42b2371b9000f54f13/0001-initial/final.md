E010 の頑健半径と保留規則を `codex/parent-3491-issue-3495-e010` の `abda0e3b1efb6575ebbc18a7e90877e8b504baf2` にコミットしました。前向き・後ろ向きの DP で別の具体値を取る全試合経路の最小費用を求め、追加棄却 1 グループ以内の確定を保留します。閾値は実測前に固定しました。単体テスト 82 件と pre-commit が通過しました。

固定起点 `8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676` の train 再計測は、両モードの全14条件で既存 baseline の入力ハッシュと採点結果に一致しました。

| モード | M1 得点後 | M2 勝者 A/B | M3 終了原因 |
| --- | ---: | ---: | ---: |
| `unconstrained` | 28/47 | 34/47 | 25/46 |
| `match_complete` | 30/47 | 34/47 | 25/46 |

[Baseline 出力](https://github.com/Motoki0705/tennis-lab/blob/abda0e3b1efb6575ebbc18a7e90877e8b504baf2/outputs/e010/baseline-train.json) の SHA-256 は `83ab7b72e3717716706dc9cae3b946c3d0370eae808014e585cd120eebd606f6` です。

変更版の主評価と `compare`、C20 の誤観測18条件×2モードを投入しました。結果受領後に半径分布と無介入で保留した点の観測根拠を照合し、実験ブランチを push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T015536Z_74fb0a71f2b9_e010-main","20261205T015536Z_2a2271a96acf_e010-c20-unconstrained","20261205T015536Z_0a01a14b3d91_e010-c20-match-complete"]}}