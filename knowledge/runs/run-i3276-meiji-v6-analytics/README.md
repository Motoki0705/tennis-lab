# 明治 multiview-v6 の3モード統計と V5 比較

明治4視点の `video_000` 全69クリップを、V5 と V6 で同一の analytics コードと C5 の入力方針により再抽出した。固定 split は train 47、val 11、test 11。V6 の人物は T2 追跡＋S1 身体配置（`max_nfev=800`）＋B0。V5 と V6 でボール NPY 345個、採用イベント620件、除外イベント293件、注釈ハッシュと時刻範囲が一致した。 [公開監査](../run-i3113-meiji-v6-quality-audit/README.md) · [入力監査](v6-input-audit.json) · [C5 の方法](../run-i2939-meiji-analytics-comparison/README.md)

## 入力と帰属

| 固定入力 | SHA-256 |
| --- | --- |
| V5 manifest | `50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7` |
| V5 SHA256SUMS | `d9a1d0ce37955b811ee4550d9f4839bd0007ae891faba60a6653df98a8fa6e0b` |
| V6 manifest | `24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955` |
| V6 SHA256SUMS | `f6cd65e6b93c5883110ea49272ccc8c928c165860aa155f2427c4e702b0a46a4` |
| V6 注釈 ID | `13f502f9a906b9426777a368004a9a441815ce814eecd7ce57e2613795eff2e5` |
| V5 自動連結 | `960d652cb89fb554460bf7c252a47a4f9ba894b6d0a2b00e9e66b52b3d1ab5c8` |
| V6 `match_default` 自動連結 | `1c4ec231365bc6b39f23f4f884ec1c6c715449bfd3f04c2ef762647a23e35d10` |
| 確認済み `projects.json` | `950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0` |
| C5 試合設定 | `278a0d9b7af3de4c5ea09272decfa12239a34cd4d4419390e2e3e951a1e56f79` |
| C1 終了原因 GT | `6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02` |
| 観測サーブ TSV | `95e39faefa2e6b18fde183207805982e4cede751216139303ddc4848dbb177b1` |
| C5 目視打者 CSV | `036e3bd6b57b852a09d87a0631b7591d5978553d3cae9ee1f5de558df5e4af1f` |

GT は公開 `annotation` ID、注釈イベント、確認済みスコアを使う。Hybrid はイベントとスコアを GT と共有し、ID は `auto_link` を使う。Auto は `auto_link`、V3 rule stream と P0 の自動採点を使う。3モード主比較は既知の clip 境界で、Auto は同じ固定 clip から境界を推定する observed 条件も測った。Auto のボール3Dは2D注釈に由来する。終了原因・サーブ試行 GT の C5 採用閾値は `high`。DB に保存した選手 ID の出典は GT で `annotation` 283区間、Hybrid・Auto の各スコープで `auto_link` 276区間ずつだった。 [DB 監査](mode-audit.json) · [Hybrid 方針](https://github.com/Motoki0705/tennis-lab/issues/3276#issuecomment-7362891959)

V6 の注釈 ID が得られない配置済み1,970行は、`clip_013` 466行、`clip_054` 751行、`clip_056` 751行の `unverified_observed_frames` と、`clip_062` 2行の `mixed_track_gap`。V6 GT は6つの未解決区間に空の global ID を保持した。該当する打者推定 `clip_054/e001` と `clip_056/e009` は `frame_global_identity_unresolved` となり、C8 の全3世代でも選手・ペア別の分子と分母への採用は0件。注釈で確認した混合区間ではフレームごとの ID を使用した。 [区間とトラック](v6-input-audit.json)

## 31指標の比較

`analytics_statistics.v10` の31指標・3モード共通1,318セル。各欄は確定／参考推定／上下限／算出不可。V5 の共通セル集計は既存 C5 の集計と一致した。S4 着地診断288セルと、打点高の bin が異なるため全モードに揃わない120セルも差表に収録した。 [C5 の V6 集計と部品精度](c5-v6-summary.json)

| モード | V5 | V6 | 算出可能セル数 V5→V6 |
| --- | ---: | ---: | ---: |
| GT | 428 / 0 / 505 / 385 | 430 / 0 / 506 / 382 | 440 → 442 |
| Hybrid | 102 / 326 / 505 / 385 | 102 / 328 / 506 / 382 | 440 → 442 |
| Auto | 0 / 56 / 72 / 1,190 | 0 / 56 / 74 / 1,188 | 56 → 56 |

差表は C5 と同じ指標・対象・フィルタ・bin 版で照合した。独立分母のある状態（`complete` または `partial`）のセル数を当該指標の出力セル数で割った値が `denominator_available_rate`。`denominator_sum` はフィルタや対象ごとの分母の合計で、同じ試合の単位を含む。分母0の上下限を残し、状態は `unavailable` と表記した。`changed_cells_excluding_reasons` は値・上下限・件数・状態・推定種別・セルの有無の変化、`changed_cells` は未判定・除外理由の変化も含む。 [モード・指標別集計](v5-v6-by-metric.csv)

- GT 全1,646セル。 [1](v5-v6-gt-01.csv) · [2](v5-v6-gt-02.csv) · [3](v5-v6-gt-03.csv) · [4](v5-v6-gt-04.csv)
- Hybrid 全1,646セル。 [1](v5-v6-hybrid-01.csv) · [2](v5-v6-hybrid-02.csv) · [3](v5-v6-hybrid-03.csv) · [4](v5-v6-hybrid-04.csv)
- Auto 全1,686セル。 [1](v5-v6-auto-01.csv) · [2](v5-v6-auto-02.csv) · [3](v5-v6-auto-03.csv) · [4](v5-v6-auto-04.csv)
- `reason_id` は未判定・除外の理由と件数を指す。 [1](cell-reasons-01.csv) · [2](cell-reasons-02.csv) · [3](cell-reasons-03.csv) · [4](cell-reasons-04.csv)
- C1 の候補・採用件数と下書き単位 ID は、セルから実行と経路を辿れる。完全な再現 JSON は全セルに採用根拠を持つ。 [セル](outcome-gt-cells.csv) · [経路](outcome-gt-routes.csv) · [実行](outcome-gt-cases.csv)

### 差の代表事例

- **追跡と身体配置**　`clip_019` のフレーム469で、トラック4の2D観測・3D関節・身体配置 root・メッシュが V6 で揃った。3D関節の有効数は0→17、root の Y は欠測→+8.849 m。フレーム549にも4人の帰属区間が続いた。Auto の第2サーブ（フレーム392）は両版で `player_03`。V5 ではその後の打球側が解決せず勝者保留、V6 ではフレーム469の打者と終端着地を結び、勝者 A を推定した。確認済みスコアも A。この点により `player_03` とペア `player_01+player_03` の `serve.second_point_win_rate` が算出不可から `[0, 1]` に移った。両版で独立分母は0。追跡と身体配置を同時に更新したため、S1 単独の寄与はこの比較からは未確定。 [Auto 差表](v5-v6-auto-04.csv) · [SceneResult の組み立て](../../../src/tennis_scene/pipeline/components/scene/assembly.py)
- **ID 連結**　`clip_056/e009` はフレーム605。V5 GT はトラック15を `player_02` とそのペアに帰属。V6 の打者は両モードでトラック4で、GT は ID とペアを保留し、Hybrid は自動連結で `player_02` と `player_02+player_04` に帰属した。`clip_062` では GT の混合区間に対し、自動連結はトラック0と1の ID を固定するため3区間292フレームが不一致だった。C5 の train の解決済み GT フレーム参照に対する不一致159→292はこの区間に由来する。val と test の解決済み参照は V6 で全件一致した。 [入力監査](v6-input-audit.json) · [ID 比較](c5-v6-summary.json)
- **着地判定**　V5/V6 の S4 着地1,510行で、着地フレームとXYZ座標、有効性の出典が一致した。条件別の深さ・コース・イン／アウトが変わったのは Auto の6打球（oracle と observed に各6行）。例えば `clip_004` のフレーム68では打者側を解決でき、同じ着地座標に対する判定が `uncertain` から `in` になった。打者側を要するコート座標の変換と母集団の帰属を通じた差である。Auto のルール接触822件の時刻と広義種別、および注釈との照合結果は両版で一致した。 [幾何の定義](../../../src/tennis_scene/analytics/geometry.py) · [C5 部品集計](c5-v6-summary.json)

### 目視打者の参照

目視ラベル111件をイベント ID・フレーム・subtype で照合し、V5 の参照ローカルトラックをフレームごとの注釈 global ID に接続した。同じレジストリで V6 の当該 ID を持つトラックが1つのときに再対応した。11件（val 8件、test 3件）のトラック ID または配列位置が変わった。`clip_056/e009` は V6 の対応を一意に決められず保留し、元の目視注記と保留理由は CSV に残した。打者の正解率は参照が解決済みの test 50件で計算し、注釈イベント50/50、rule stream 46/50。打者交換の既存 C5 診断は両ストリームが対応する46件で実行した。 [変更した12件](v6-input-audit.json) · [V6 参照 CSV](hitter-reference-v6.csv)

## C8 デモ DB

PostgreSQL 17.12・Alembic `0008` の空 DB から、注釈 ID の GT high、全確信度、全確信度＋S4 幾何の3世代を生成した。各32指標・1,646セル。幾何ありの最大化は確定292、参考推定567、上下限383、算出不可404。中・低確信ラベルを出典に含むスカラーには参考推定を適用した。4,938行・全列の統計 CSV は `template0` から作る復元 DB とバイト一致し、69本の4視点と出典列も読めた。 [指標別件数と空欄の理由](demo-by-metric.csv) · [C8 の方法](../run-i3002-meiji-gt-demo-db/README.md)

配布ダンプは21,014,143バイト、SHA-256 `1dc15ee7907c1da59ab5604b587d6c1f1a889135a0f99936f314a082967d9c67`。デモの版の連番に合わせて、非公開データセット `tennis-lab-meiji-stats-demo` で公開 multiview-v6 由来のデモを `v6/` から `v4/` に移した。1コミットで移動し、ルート README の最新版を `v4/` に更新した。新しい revision `97485f63ef5394029b60fe85393e771f72e63b3b` の全17ファイルを再取得して照合し、v1〜v3 の11ファイルの同一性、`v4/` の4ファイルの予定ハッシュ、LFS パスの付け替え、非公開設定を確認した。 [配置コミットと取得ハッシュ](demo-publication.json)

## 再現と参照のハッシュ

実行コードは `51467682f4edd61ab80d9d207a96a1d33f86b660`。Python はこのコミットの依存を使う。PostgreSQL 17 の空 DB に `db upgrade` を適用し、各 DB に同じ所有チームを1つ作成する。`DATA_ROOT` は明治データを含むルート、`V5_LINKS_DIR` は固定の V5 自動連結、`OWNER` と `DATABASE_URL` は各 DB の接続先を指定する。`RUN_DIR` はこの run へのパス。V6 は別々の空 DB・出力先から生成して照合した。V5 の比較 JSON の SHA-256 は `de0ebc02a2e71a6b2e00bc4d7eea2a4259fe7ddff2693e0f5b684832206e745c`。 [V5 自動連結の再現](../run-i2935-v5-analytics-modes/README.md#再現)

```bash
# 各実行用 DB について DATABASE_URL と OWNER を設定する。
export OUT=outputs/c14-repro/v5
bash "$RUN_DIR/repro.sh" v5

# 独立した V6 用 DB を2つ作り、OUT と接続先を指定して各1回実行する。
export OUT=outputs/c14-repro/v6-a
bash "$RUN_DIR/repro.sh" v6
cmp "$OUT/SHA256SUMS" "$RUN_DIR/v6-reference-sha256.txt"

# デモ専用 DB の接続先、PG_CONTAINER・PGDATABASE・PGUSER・RESTORE_DB を指定する。
export OUT=outputs/c14-repro/demo VERSION_DIR=outputs/c14-repro/dump
bash "$RUN_DIR/repro.sh" demo

.venv/bin/python "$RUN_DIR/publish_differences.py" \
  --v5 outputs/c14-repro/v5 --v6 outputs/c14-repro/v6-a --demo outputs/c14-repro/demo \
  --out outputs/c14-repro/tables
```

無介入参照は `comparison.json` の `oracle.metrics`・`diagnostic_metrics`・`non_common_cells` にある GT／Hybrid／Auto と、`benchmark_observed` にある observed の Auto。再現の照合対象は C5 の診断も含む全 JSON、打者参照、入力監査の3点で、独立した2回の生成でバイトハッシュが一致した。実測は V6 が627.77秒と634.89秒、V5 が854.47秒、デモ DB の生成と復元が834.01秒。デモ配布物のハッシュはその配布版に対応し、再現時は生成した DB と復元 DB の CSV を照合する。 [一致した SHA-256](v6-reference-sha256.txt)
