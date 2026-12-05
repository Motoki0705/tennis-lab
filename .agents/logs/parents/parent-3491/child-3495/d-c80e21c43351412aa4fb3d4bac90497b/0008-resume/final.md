E011 を `codex/parent-3491-issue-3495-e002` の `5205bb95b17b3a6e05179e195c45437dad2d33e2` に push しました。指定の main・E006・E007・E008 を統合し、train の両モードで全28条件を評価しました。**公式判定は `adopt: false`** です。新規の誤確定は0件でしたが、E4 の既存の誤確定と正解経路の不成立が残りました。 [#3495 の実行証拠](https://github.com/Motoki0705/tennis-lab/issues/3495#issuecomment-7429945290)

### 無介入の M1〜M3

単独実験の列は固定対照からの増分です。確定した点の集合も単独実験の寄与と一致しました。

| モード | 指標 | 対照 | E006 | E007 | E008 | E011 |
|---|---|---:|---:|---:|---:|---:|
| `unconstrained` | M1 | 28/47 | 0 | +2 | 0 | 30/47 |
| `match_complete` | M1 | 30/47 | 0 | +2 | 0 | 32/47 |
| 両モード | M2 | 34/47 | 0 | 0 | 0 | 34/47 |
| 両モード | M3 | 25/46 | 0 | 0 | +1 | 26/46 |

### M4 の保持

両モード共通で、seed 42・43・44 の順です。B5 は各34点、E4 は各25点が分母です。

| 条件 | 対照 | E006 | E007・E008 各単独 | E011 |
|---|---:|---:|---:|---:|
| B5 0.1% | 25・24・24 | 29・29・28 | 25・24・24 | **30・30・29** |
| B5 0.25% | 13・14・11 | 24・28・26 | 13・14・11 | **24・29・27** |
| E4 ±1・±2フレーム | 全seed 0 | 全seed 0 | 全seed 0 | 全seed 0 |

B5 の6条件中5条件で、E006 単独より `clip_050` が1点ずつ上積みされました。E4 ±1フレームの seed 43 では、両モードで対照と同じ `clip_055` の開始位置に誤確定が1件残りました。ほかの E4 5条件は `one_point_per_clip_infeasible` で、正解スコアの包含は0/47、正解経路は不成立でした。 [公式比較](https://github.com/Motoki0705/tennis-lab/blob/5205bb95b17b3a6e05179e195c45437dad2d33e2/outputs/e011/compare.json)

E009 の `ca7512f146a2ad9cc4b39144ec9f75b22aa05b20` とのマージ試算では、`evidence.py`、`rules.py`、`sequence/baseline.py`、`sequence/observations.py` に競合が出ました。取り込み時は、`contact_timing.py` の接触区間と E006 の除外区間、`build_graph` での時刻解決と1クリップ1得点制約の適用順、評価入口と DP が使う開始エンドの根拠を照合します。 [競合箇所の詳細](https://github.com/Motoki0705/tennis-lab/blob/5205bb95b17b3a6e05179e195c45437dad2d33e2/outputs/e011/e009-preflight.md)

対象テスト246件と pre-commit が通過しました。評価は最大19.83秒／条件、ピーク RSS 977,308 KiB でした。実行コマンドと出力の SHA-256 は記録にまとめ、push した HEAD で CI の起動を確認しました。 [実行記録](https://github.com/Motoki0705/tennis-lab/blob/5205bb95b17b3a6e05179e195c45437dad2d33e2/outputs/e011/handoff.md) ・ [CI] (https://github.com/Motoki0705/tennis-lab/actions/runs/47465498251)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}