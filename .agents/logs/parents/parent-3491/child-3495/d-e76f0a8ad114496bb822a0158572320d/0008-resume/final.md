E007 の採否は **`adopt: false`** でした。1クリップ1得点の制約により、無介入の train で M1 が両モードとも2点増え、誤確定は0件でした。

| モード | M1 得点後スコア | M2 勝者 A/B | M3 終了原因 |
| --- | ---: | ---: | ---: |
| `unconstrained` | 28/47 → 30/47 | 34/47 | 25/46 |
| `match_complete` | 30/47 → 32/47 | 34/47 | 25/46 |

追加で確定したのは clip_041（ゲーム2–3、ポイント2–1）と clip_042（ゲーム2–3、ポイント2–2）です。両点とも参照と一致しました。clip_041 の e011 のサーブ結果と終了原因は保留で、誤確定0件でした。独立再生による最小棄却の上限と DP の確定数の差は、主指標3項目すべてで0でした。

全28条件を比較しました。E4 ±1 の seed 42・44 と E4 ±2 の全 seed では、両モードで経路が成立せず、`one_point_per_clip_infeasible` として全項目を保留しました。勝者 A/B の保持は0/25、得点包含は0/47、正解経路は不成立でした。M4 の保持率は全条件で baseline と同じです。経路が成立した E4 ±1 の seed 43 では、baseline と同じ開始時刻の誤確定1件が残りました。

`codex/parent-3491-issue-3495-e001` に `f4dd3a174ac638508f480c3ecbc3d0b212f0c3ae` を push しました。89テストと pre-commit が成功し、条件別の最大ピーク RSS は976,732 KiB、最大壁時計は21.170秒でした。CI は確認時点で実行中です。 [実行コマンド・全条件の結果・SHA-256](https://github.com/Motoki0705/tennis-lab/blob/f4dd3a174ac638508f480c3ecbc3d0b212f0c3ae/outputs/e007/reviewed/E007-evidence.md) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47463159861)

照合時に既存の `baseline.md` の val 集計がツール出力に含まれました。E007 の採点・診断成果物に含まれるクリップは train の47点に限られることを確認しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}