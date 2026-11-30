C4 を取り込み、`analytics.auto_score.v4` で固定 v5 の比較と両方向の置き換えを再実行しました。両ブランチを push 済みです。

- 実装 `codex/parent-2748-issue-2939-primary` · [`d2e01cb1036484319c0a4f8775c8134cac5c3bb1`](https://github.com/Motoki0705/tennis-lab/commit/d2e01cb1036484319c0a4f8775c8134cac5c3bb1)
- 記録 `codex/parent-2748-issue-2939-record` · [`cfdb90b8d2ebc2a29198a2648777972b4a97543f`](https://github.com/Motoki0705/tennis-lab/commit/cfdb90b8d2ebc2a29198a2648777972b4a97543f) · [比較表と再現手順](https://github.com/Motoki0705/tennis-lab/blob/cfdb90b8d2ebc2a29198a2648777972b4a97543f/knowledge/runs/run-i2939-meiji-analytics-comparison/README.md)

**31指標の主表は、3モード共通の1,318セルです。**

| モード | 確定値 | 参考推定 | 上下限 | 算出不可 | セル状態 `complete / partial / unavailable` |
|---|---:|---:|---:|---:|---:|
| GT | 428 | 0 | 505 | 385 | 87 / 353 / 878 |
| Hybrid | 102 | 326 | 505 | 385 | 87 / 353 / 878 |
| Auto | 0 | 56 | 72 | 1,190 | 2 / 54 / 1,262 |

共通集合の外には、GT・Hybrid の40セルと Auto の80セルがありました。いずれも打点高のbinの違いで、内訳は条件付き得点率が8／16セル、条件付き打球ミス率が32／64セルです。イベントをルールに替えた段で80セルが追加され、40セルが消失しました。逆方向では40セルが追加され、80セルが消失しました。スコアの交換では両方向ともゲーム・スコア系24セルのうち22セルが変わりました。

**境界別のスコア再計測**では、Auto は両境界で69本に1点ずつ保存し、test の勝者チームは2/11点で一致しました。

| 固定クリップの境界 | 正解カウントを含む 前／後 | 単一カウントで正解 前／後 | 停止／中断 |
|---|---:|---:|---:|
| oracle | 69/69・69/69 | 27/69・26/69 | 0／0 |
| observed | 4/69・4/69 | 2/69・1/69 | 1／64 |

observed は test の `clip_004` の `contact_side_unknown` で停止しました。test の得点後カウントは、oracle が正解を含む11/11・単一正解4/11、observed はともに0/11でした。ゲーム・スコア系の推定種別は oracle が上下限18・算出不可6、observed が算出不可24です。

**検証**は analytics 単体429件（追加3件、17.89秒）、PostgreSQL 結合40件（83.28秒）、境界検査48件（95.55秒）が通過しました。`db check` は差分0、pre-commit は1.29秒、`kg_repro_paths.py` は14.53秒、`kg_validate.py` は25.67秒で通過しました。v5 の別rootでの再実行は90.36秒と83.87秒でバイト一致し、pin・root・境界の不一致は拒否されました。

observed の結果は切り出し済みの固定69本に対するものです。分割していない `video_000` の実測とPR作成は段階Bに残しています。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}