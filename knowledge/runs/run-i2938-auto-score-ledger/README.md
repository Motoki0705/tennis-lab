# Meiji v5 の Auto スコア復元（#2938）

## 境界ごとの評価

Meiji v5 の同じ69クリップを oracle と observed の境界で取り込み、C3 が推定した全点を時系列で採点した。明示した初期スコアと試合設定を固定し、確認済みカウントは評価の照合に使った。oracle は入力で1クリップ1点と定めるため、C3 の保留点は A/B 両方に分岐して保留理由を保存した。observed は C3 が各クリップ内の点区間を検出し、区間の成立やサーブの連続性を判断できない保留で停止する。この条件は未分割映像に近い。評価対象はいずれも同じ切り出し済みクリップ。 [実装と保留理由の分類](https://github.com/Motoki0705/tennis-lab/blob/8952f4e5b270d7bede82a4b59b8ff4823ea6d8f9/src/tennis_scene/analytics/README.md#restore-scores-in-auto)

候補はカウント・セットの初回サーバー・A 側エンド・タイブレーク状態が等しければ統合し、1点1,024状態を上限とした。サーブチームは一意な S3 割り当てを使った。サーバーの矛盾を示す C3 または S3 の観測は絞り込みから外し、理由を残した。

### 開発比較

train 47・val 11 で、サーブチームのみとエンド併用を比べた。test のクリップは順序のために残し、勝者・サーブ・エンド・C3 の保留理由を伏せた。選択基準は、得点後の包含、単一候補の一致、候補の総数の順。同点ならサーブチームのみを選ぶ。

| 境界 | 絞り込み | 得点後包含 | 単一候補で一致 | 候補総数 | 停止 / 中断 |
|---|---|---:|---:|---:|---:|
| oracle | サーブチームのみ | 58/58 | 22/58 | 128 | 0 / 0 |
| oracle | サーブチームとエンド | 58/58 | 22/58 | 128 | 0 / 0 |
| observed | サーブチームのみ | 7/58 | 5/58 | 9 | 1 / 50 |
| observed | サーブチームとエンド | 7/58 | 5/58 | 9 | 1 / 50 |

両境界とも同点規則で `service` を選んだ。observed の開発比較は train の `clip_008` で `contact_side_unknown` により停止した。

### oracle の結果

| split | 単一カウント一致 前 / 後 | 真の状態 前 / 得点後スコアを含む | ゲーム数が1通りで一致 前 / 後 | 停止 / 中断 |
|---|---:|---:|---:|---:|
| train | 18/47 / 17/47 | 47/47 / 47/47 | 39/47 / 37/47 | 0 / 0 |
| val | 5/11 / 5/11 | 11/11 / 11/11 | 9/11 / 9/11 | 0 / 0 |
| test | 4/11 / 4/11 | 11/11 / 11/11 | 8/11 / 9/11 | 0 / 0 |
| 全体 | 27/69 / 26/69 | 69/69 / 69/69 | 56/69 / 55/69 | 0 / 0 |

停止は0回。`clip_004` の `contact_side_unknown` は点別の根拠に残った。`clip_035` でも `multiple_points_or_server_conflict` を記録し、サーブ観測による絞り込みを外した。得点後の候補数1〜6の分布は26・24・10・4・1・4点で、前向き探索は最大9状態。得点後ゲーム数は55点が参考推定、14点が上下限だった。 [oracle の集計と点別結果](score-candidates.json)

### observed の結果

| split | 単一カウント一致 前 / 後 | 真の状態 前 / 得点後スコアを含む | ゲーム数が1通りで一致 前 / 後 | 停止 / 中断 |
|---|---:|---:|---:|---:|
| train | 2/47 / 1/47 | 3/47 / 3/47 | 3/47 / 3/47 | 0 / 44 |
| val | 0/11 / 0/11 | 1/11 / 1/11 | 1/11 / 1/11 | 0 / 10 |
| test | 0/11 / 0/11 | 0/11 / 0/11 | 0/11 / 0/11 | 1 / 10 |
| 全体 | 2/69 / 1/69 | 4/69 / 4/69 | 4/69 / 4/69 | 1 / 64 |

test の `video_000/clip_004` で `contact_side_unknown` により停止し、後続64点が `score_chain_interrupted` になった。C3 は観測区間から全69クリップに1点ずつ保存した。スコアの遷移を得た4点はすべて参照を包含した。得点後の候補は1つが1点、2つが3点で、前向き探索は最大2状態。得点後ゲーム数は4点が参考推定、65点が算出不可だった。 [observed の集計と点別結果](score-candidates-observed.json)

点前はカウント・サーブチーム・参照があるエンドを、点後はカウントを照合した。ソフトテニスのセット比較対象は0件。旧方式の単一列は前後各1/69が一致した。観測境界の停止条件を oracle にも適用した前回は包含4/69・停止1回だった。 [前回の oracle 評価](https://github.com/Motoki0705/tennis-lab/blob/1b98f23b55854181e67807a4560be4f07f203f40/knowledge/runs/run-i2938-auto-score-ledger/score-candidates.json)

## 統計セル

主比較は oracle ingest の C3 v9 と C4 v10 の共通1,686セル。observed は同じ境界で生成した C3 v9 と照合した。

| 境界・集計 | 確定値 | 参考推定 | 上下限 | 算出不可 |
|---|---:|---:|---:|---:|
| oracle C3 v9 | 0 | 56 | 54 | 1,576 |
| oracle C4 v10 | 0 | 56 | 72 | 1,558 |
| observed C3 v9 | 0 | 56 | 54 | 1,576 |
| observed C4 v10 | 0 | 56 | 54 | 1,576 |

| C4 のゲーム・スコア系24セル | 確定値 | 参考推定 | 上下限 | 算出不可 |
|---|---:|---:|---:|---:|
| oracle | 0 | 0 | 18 | 6 |
| observed | 0 | 0 | 0 | 24 |

oracle ではゲーム・スコア系の18セルが C3 の算出不可から `[0, 1]` に移った。候補から対象機会を特定し、結果依存経路を独立分母から外したため。observed では停止前の4点にゲーム終了や対象機会がなく、C3 v9 と値・端点・状態が一致した。

## 候補方式の再現

上記の実装コミットから実行する。`$c3_oracle` と `$c3_observed` は C3 正式レビュー時の各境界の `metrics.json`（v9）。比較関数は記録 checkout の隣の C3 記録から読み込む。バイト比較はモードごとに、新規 DB の最初の ingest 同士で行う。両 DB に owner team を用意する。

```bash
DATABASE_URL="$oracle_db" OWNER="$oracle_owner" LINKS="$links" BOUNDARIES=oracle \
  C3_AUTO_REPORT="$c3_oracle" OUT=outputs/2938-oracle \
  bash "$record_checkout/knowledge/runs/run-i2938-auto-score-ledger/repro-candidates.sh"
DATABASE_URL="$observed_db" OWNER="$observed_owner" LINKS="$links" BOUNDARIES=observed \
  C3_AUTO_REPORT="$c3_observed" OUT=outputs/2938-observed \
  bash "$record_checkout/knowledge/runs/run-i2938-auto-score-ledger/repro-candidates.sh"
cmp outputs/2938-oracle/score-candidates.json "$record_checkout/knowledge/runs/run-i2938-auto-score-ledger/score-candidates.json"
cmp outputs/2938-observed/score-candidates.json "$record_checkout/knowledge/runs/run-i2938-auto-score-ledger/score-candidates-observed.json"
```

| 境界 | 全体 | ingest | 開発比較 | 統計生成 | 評価 | C3 統計入力 SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| oracle | 57.08秒 | 21.10秒 | 2.86秒 | 15.72秒 | 3.36秒 | `a247d4db0508f12a26ad7868a950ebc0843a102335962b5c5c46c59ecb718e5f` |
| observed | 57.29秒 | 21.07秒 | 2.95秒 | 16.05秒 | 3.21秒 | `e96e268aed551cbbf58cf9f9865d6101c71732af85c4e1c5c03517a3f1da95f3` |

両方式とも終了値0。PostgreSQL 17.12 の `db check` で Alembic 0007 とモデルの差分0件を確認した。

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
