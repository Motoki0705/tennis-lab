# Meiji v5 の Auto スコア復元（#2938）

## 候補による復元

正式レビューで指摘された停止条件を修正し、Meiji v5 の69クリップを同じ初期設定と oracle クリップ境界で再実行した。ポイント数やサーブの矛盾、プレー区間の不確かさを示す C3 の保留理由はスコア列を停止させる。成立した点で勝者が未確定なら A/B の両方に分岐し、カウント・セットの初回サーバー・A 側エンド・タイブレークの進行状態が等しい候補をまとめる。候補の上限は1点あたり1,024状態。 [実装と保留理由の分類](https://github.com/Motoki0705/tennis-lab/blob/c0f4cc0b65e33a75515b741785ca601ff64d80a3/src/tennis_scene/analytics/README.md#restore-scores-in-auto)

開発比較は、`projects.json` と照合して保存した参照の train 47・val 11 で行った。test のクリップを順序のために残し、勝者・サーブ・エンドと C3 の保留理由を伏せた。 [保存した参照](metrics.json)

開発時の基準は、真の得点後スコアを含む点数、単一の得点後候補が正解した点数、得点後の候補の総数の順。同点ならエンドの観測を追加しない規則を選ぶと決めた。

| 絞り込み | 真の得点後スコアを含む train / val | 単一候補で一致 train / val | 候補の総数 | 停止 |
|---|---:|---:|---:|---:|
| S3 の一意なサーブチーム | 6/47 / 1/11 | 4/47 / 1/11 | 9 | 1 |
| 同上とサーブのコート側・エンド | 6/47 / 1/11 | 4/47 / 1/11 | 9 | 1 |

両方式とも train の `clip_008` で `contact_side_unknown` により停止し、後続の開発用50点を中断した。事前の同点規則で `service` を選び、全69点に適用した。 [候補評価の集計と点別結果](score-candidates.json)

| split | 旧方式の前・後一致 | 単一スコア一致 前 / 後 | 真の状態を含む 前 / 得点後スコア | ゲーム数が1通りで一致 前 / 後 | 停止 / 停止後の中断 |
|---|---:|---:|---:|---:|---:|
| train | 1/47 | 2/47 / 1/47 | 3/47 / 3/47 | 3/47 / 3/47 | 0 / 44 |
| val | 0/11 | 0/11 / 0/11 | 1/11 / 1/11 | 1/11 / 1/11 | 0 / 10 |
| test | 0/11 | 0/11 / 0/11 | 0/11 / 0/11 | 0/11 / 0/11 | 1 / 10 |
| 全体 | 1/69 | 2/69 / 1/69 | 4/69 / 4/69 | 4/69 / 4/69 | 1 / 64 |

最初の停止は test の `video_000/clip_004`。C3 の `contact_side_unknown` でサーブ側が確立せず、後続64点は `score_chain_interrupted` になった。レビューの再現例 `clip_035` は中断区間にあり、C3 の `multiple_points_or_server_conflict` が点別の根拠に残った。 [点別結果](score-candidates.json)

停止前に遷移を得た4点は、すべて参照を候補に含んだ。点前はカウント・サーブチーム・参照があるエンドを、点後はカウントを照合した。得点後は候補1つが1点、2つが3点、候補を出せなかったのは65点。前向き探索は最大2状態だった。ゲーム数の得点後参考推定は4点、算出不可は65点。セット比較対象は0件。試験版では包含69/69、単一スコア前27/69・後26/69、ゲーム数の単一一致前56/69・後55/69、停止0だった。 [試験版の評価](https://github.com/Motoki0705/tennis-lab/blob/7530dcfc91eebc422fa134c96a2a1efc40fe9614/knowledge/runs/run-i2938-auto-score-ledger/score-candidates.json)

| 統計 | 確定値 | 参考推定 | 上下限 | 算出不可 |
|---|---:|---:|---:|---:|
| 正式レビュー後の C3 Auto v9 | 0 | 56 | 54 | 1,576 |
| C4 Auto v10（試験版） | 0 | 56 | 72 | 1,558 |
| C4 Auto v10（停止条件修正後） | 0 | 56 | 54 | 1,576 |

停止前の4点では、ゲームが終わった遷移やスコア指標の機会がなかった。ゲーム・スコア系の24セルは算出不可で、試験版で `[0, 1]` だった18セルも算出不可になった。1,686の共通セルは、C3 v9 と値・端点・状態が一致した。C4 は停止理由と中断点数をスコア指標の根拠に保持した。 [C3 v9 の結果](../run-i2937-auto-point-rule-stream/README.md#auto-の集計セル)

### 候補方式の再現

上記の実装コミットの checkout から実行する。セル照合には正式レビュー後の C3 の再現で生成した `auto-oracle/metrics.json`（`analytics_statistics.v9`）を指定する。単一列の一致率には同梱の `metrics.json` を使う。比較関数は記録 checkout にある隣の C3 記録の `compare.py` から読み込む。点別結果には DB の S3 行 ID が含まれるため、バイト比較は新規 DB の最初の ingest 同士で行う。

```bash
OWNER="$owner" LINKS="$links" C3_AUTO_REPORT="$c3_report" OUT=outputs/2938-candidates-replay \
  bash "$record_checkout/knowledge/runs/run-i2938-auto-score-ledger/repro-candidates.sh"
```

終了値は0、全体は70.87秒。内訳は ingest 43.46秒、開発比較2.27秒、統計生成10.58秒、最終評価2.50秒。PostgreSQL 17.12 の `db check` で Alembic 0007 とモデルの差分0件を確認した。C3 v9 の統計入力の SHA-256 は `a247d4db0508f12a26ad7868a950ebc0843a102335962b5c5c46c59ecb718e5f`。 [出力と測定条件](score-candidates.json)

## 旧方式の基準値

PostgreSQL 17.12 と CPU で、C3 のルール推定ポイントから試合スコアを復元した。Auto はソフトテニス9ゲーム制のダブルス、ゲーム・ポイント各0–0、初回サーバー A、最初の A 側 +Y で開始した。復元の保存後に `projects.json` を開き、固定 train 47・val 11・test 11 の全69クリップを試合の時系列で評価した。クリップ境界は oracle。閾値の調整は行っていない。 [実装コミット](https://github.com/Motoki0705/tennis-lab/commit/eda332d56fcd0e3b2084e4afb8bea7613283b014)

| 入力 | SHA-256 |
|---|---|
| `meiji_4cam/multiview-v5` manifest | `50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7` |
| 本番 `auto_link` sidecar | `960d652cb89fb554460bf7c252a47a4f9ba894b6d0a2b00e9e66b52b3d1ab5c8` |
| C2 の [match-settings.json](../run-i2935-v5-analytics-modes/match-settings.json) | `278a0d9b7af3de4c5ea09272decfa12239a34cd4d4419390e2e3e951a1e56f79` |
| 評価 v4 manifest | `8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c` |
| 評価 `projects.json` | `950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0` |
| C3 oracle 統計 `analytics_statistics.v8` | `a6eb565808c3f140ad01839f0eeef399e4234abbb0de46795d0751365a24777c` |

## 一致率と停止

一致数は保存された遷移のうち確定カウントと一致した件数。分母には保留も含む。ソフトテニスなのでセットカウントの比較対象は0件だった。 [全クリップの前後カウントと理由](metrics.json)

| split | ポイント前の全カウント | ポイント後の全カウント | ゲーム数 前 / 後 | 停止 / 停止後の保留 |
|---|---:|---:|---:|---:|
| train | 1/47 | 1/47 | 1/47 / 1/47 | 1 / 45 |
| val | 0/11 | 0/11 | 0/11 / 0/11 | 0 / 11 |
| test | 0/11 | 0/11 | 0/11 / 0/11 | 0 / 11 |
| 全体 | 1/69 | 1/69 | 1/69 / 1/69 | 1 / 67 |

`clip_000` は A の得点と判定され、0–0 から 1–0 への遷移が一致した。最初のずれは train の `video_000/clip_001`（開始173.419秒）で、C3 の `no_decisive_contact` により勝者側が未確定となった。C4 は `winner_side_unresolved` で停止し、そこまでの 1–0 を前スコア候補として保持した。候補を含む前スコアは2/69一致した。候補は統計の分母に入れていない。以降の67点は `score_chain_interrupted`。復元した遷移で確定値との不一致は0件だった。

点候補は各クリップ1件だった。C3 の観測を後続クリップも含めて独立に比べると、勝者コート側32/69、勝者チーム29/69、サーブコート側66/69、サーブチーム63/69が一致した。隣接68組のうち参照のエンド交代は7組だった。C3 の S3 マップでエンドが変わったかを判定できた56組はすべて一致し、交代5組を捉えた。復元したスコアが到達した範囲にはエンドの交代がなかった。

## C3 からの統計セルの変化

1,686セルのキーが一致した。C3 と C4 の両方で complete 2、partial 108、unavailable 1,576。推定種別は参考推定110、算出不可1,576で、分子・分母・値・端点も一致した。最初の1点はゲームを閉じず、ブレークポイント、ゲームポイント、マッチポイントのいずれでもないため、スコアとゲームの24セルは算出不可だった。停止した点と後続点の理由は、スコア指標の `unknown_by_reason` に残った。 [C3 の記録](https://github.com/Motoki0705/tennis-lab/tree/210a1f86cb57d59ffa1eedb3fcbb567da8b1433f/knowledge/runs/run-i2937-auto-point-rule-stream) · [セル照合の集計](metrics.json)

## 再現

旧方式の実装コミット `eda332d56fcd0e3b2084e4afb8bea7613283b014` の checkout から、新規 DB に owner team を登録して実行する。PostgreSQL の `DATABASE_URL`、owner team ID、固定 `auto_link`、旧 C3 の `auto-oracle/metrics.json`（`analytics_statistics.v8`）を指定する。比較関数はスクリプトと同じ記録 checkout にある隣の C3 記録の `compare.py` から読み込む。

```bash
OWNER="$owner" LINKS="$links" C3_AUTO_REPORT="$c3_metrics" OUT=outputs/2938-replay \
  bash "$record_checkout/knowledge/runs/run-i2938-auto-score-ledger/repro.sh"
```

修正後の手順で再実行し、終了値0、全体68.82秒で `metrics.json` のバイト一致を確認した。内訳は ingest 43.28秒、統計生成10.62秒、照合6.62秒で、`db check` の差分は0件だった。
