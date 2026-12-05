E004（H006）の計測を完了し、`codex/parent-3491-issue-3495-e004` に `daf09f98bd8a826d793bb8d1b52b18f67c72c17e` を push しました。**数値区間を出せた1,564セルのうち991セルで区間が縮みました。参照を常に含むという条件は未達です。** テスト19件と pre-commit が通過し、同じ HEAD の CI は実行中です。[実験コミット](https://github.com/Motoki0705/tennis-lab/commit/daf09f98bd8a826d793bb8d1b52b18f67c72c17e) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47455901278)

C21 は、点ごとにサーバー・勝敗・試行番号の候補を組み合わせて得点率やゲーム率の上下限を出し、点の対応や観測が不足する場合は理由付きで保留します。E004 は得点率、キープ・ブレーク率、ダブルフォルト数、終了原因別の得失点数など58セルを対象に、完全な最小棄却経路上で上下限を計算します。分母が経路で変わる比率も有理数で求め、数ゲームの全経路列挙と一致しました。ゲームは全構成点が train に属する場合に数えました。[C21 の集計](https://github.com/Motoki0705/tennis-lab/blob/daf09f98bd8a826d793bb8d1b52b18f67c72c17e/src/tennis_scene/analytics/statistics_sequence.py) · [E004 の計算](https://github.com/Motoki0705/tennis-lab/blob/daf09f98bd8a826d793bb8d1b52b18f67c72c17e/src/tennis_scene/analytics/point_outcome/sequence/path_intervals.py#L104)

| Train・無介入 | 確定点のみ | 点ごとの区間 | 経路上の区間 | 参照 |
|---|---:|---:|---:|---:|
| A のリターン得点率 | 8/19 | [4/13, 15/26] | [5/13, 13/28] | 6/13 |
| B のサービス得点率 | 11/19 | [11/26, 9/13] | [15/28, 8/13] | 7/13 |

両モードで、無介入では算出できた参照値54件中52件を包含しました。外れた2件は、参照側にも未確定試行があるファーストサーブ成功率です。全条件で参照の可能範囲と経路区間が交わらなかったのは、E4 ±2フレームの得点数だけでした。台帳は47点で、経路上の区間は seed 42 が43–45点、43・44が44–45点でした。

| 劣化条件 | 参照の可能範囲を全て含んだセル[local path] 42・43・44） | 対応する対照からの最大幅増加 |
|---|---:|---:|
| B5 0.1% | 53・53・52 | 比率50ポイント、件数4 |
| B5 0.25% | 54・54・54 | 比率100ポイント、件数15 |
| E4 ±1フレーム | 55・55・55 | 比率100ポイント、件数16 |
| E4 ±2フレーム | 53・53・53 | 比率100ポイント、件数17 |

| Train の主・副指標 | `unconstrained` | `match_complete` | Baseline 差 |
|---|---:|---:|---:|
| M1 得点後スコア | 28/47 | 30/47 | 0 |
| M2 勝者 A/B | 34/47 | 34/47 | 0 |
| M3 終了原因 v2 | 25/46 | 25/46 | 0 |
| 無介入の誤確定／正解包含／連結経路 | 0件[local path] | 0件[local path] | 変化なし |

M4 も全 seed で一致しました。B5 0.1% は25・24・24/34、B5 0.25% は13・14・11/34、E4 は両強度で0/25です。劣化時の誤確定と、E4 の5条件での正解経路欠落も baseline と同じでした。1条件の最大は **10.627秒・1,040,196 KiB**、区間集計単体は最大0.775秒でした。

実行は `evaluate --terminal-mode unconstrained --terminal-mode match_complete --split train` を両版で使い、E004 に `--team-statistics` を追加して `compare` で照合しました。Baseline ジョブは出力保存後の一時ディレクトリ削除で終了値1を返しましたが、結果は保存済みの28条件すべてと一致しました。[実行コマンド](https://github.com/Motoki0705/tennis-lab/blob/daf09f98bd8a826d793bb8d1b52b18f67c72c17e/outputs/e004/run_candidate_and_compare.sh) · [全セルの区間と参照](https://github.com/Motoki0705/tennis-lab/blob/daf09f98bd8a826d793bb8d1b52b18f67c72c17e/outputs/e004/intervals.csv) · [条件別集計](https://github.com/Motoki0705/tennis-lab/blob/daf09f98bd8a826d793bb8d1b52b18f67c72c17e/outputs/e004/summary.csv) · [出力5点の SHA-256](https://github.com/Motoki0705/tennis-lab/blob/daf09f98bd8a826d793bb8d1b52b18f67c72c17e/outputs/e004/sha256.txt)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}