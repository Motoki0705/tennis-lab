# Meiji v5 の Auto スコア復元（#2938）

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

実装コミットの checkout をカレントディレクトリにする。PostgreSQL の `DATABASE_URL` と既存の owner team ID、固定 `auto_link`、C3 の再現が出力した `auto-oracle/metrics.json` を指定する。C3 記録ブランチのコミットはセル比較関数の参照に使う。

```bash
OWNER="$owner" LINKS="$links" C3_AUTO_REPORT="$c3_metrics" OUT=outputs/2938-replay \
  bash "$record_checkout/knowledge/runs/run-i2938-auto-score-ledger/repro.sh"
```

一括実行は終了値0、58.42秒。内訳は ingest 22.60秒、統計生成15.01秒、照合7.67秒で、`db check` は Alembic 差分0件だった。初回の照合は参照パスの形式検査で停止した。評価スクリプトを修正して新しい DB スコープで一括実行し、同じ集計結果を得た。
